# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.encoders.conformer import ConformerEncoder
from emg2qwerty.encoders.tds import MultiBandRotationInvariantMLP
from emg2qwerty.encoders.transformer import TransformerEncoder
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import SpectrogramNorm
from emg2qwerty.transforms import Transform


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            self.train_dataset = ConcatDataset(
                [
                    WindowedEMGDataset(
                        hdf5_path,
                        transform=self.train_transform,
                        window_length=self.window_length,
                        padding=self.padding,
                        jitter=True,
                    )
                    for hdf5_path in self.train_sessions
                ]
            )
        if stage in (None, "fit", "validate"):
            self.val_dataset = ConcatDataset(
                [
                    WindowedEMGDataset(
                        hdf5_path,
                        transform=self.val_transform,
                        window_length=self.window_length,
                        padding=self.padding,
                        jitter=False,
                    )
                    for hdf5_path in self.val_sessions
                ]
            )
        if stage in (None, "test"):
            self.test_dataset = ConcatDataset(
                [
                    WindowedEMGDataset(
                        hdf5_path,
                        transform=self.test_transform,
                        # Evaluate on the full session.
                        window_length=None,
                        padding=(0, 0),
                        jitter=False,
                    )
                    for hdf5_path in self.test_sessions
                ]
            )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )


class CTCModule(pl.LightningModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16
    ATTENTION_CHUNK_SIZE: ClassVar[int] = 512
    ATTENTION_CHUNK_CONTEXT: ClassVar[int] = 64

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        encoder: DictConfig,
        encoder_output_size: int | None = None,
    ) -> None:
        super().__init__()
        hyperparameters = {
            "in_features": in_features,
            "mlp_features": list(mlp_features),
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
            "decoder": decoder,
            "encoder": encoder,
            "encoder_output_size": encoder_output_size,
        }
        self.save_hyperparameters(
            {
                name: OmegaConf.to_container(value, resolve=True)
                if OmegaConf.is_config(value)
                else value
                for name, value in hyperparameters.items()
            }
        )

        num_features = self.NUM_BANDS * mlp_features[-1]
        output_size = (
            num_features if encoder_output_size is None else encoder_output_size
        )

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            instantiate(encoder, num_features),
            # (T, N, num_classes)
            nn.Linear(output_size, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        encoder = self.model[3]
        if not isinstance(encoder, (TransformerEncoder, ConformerEncoder)):
            return self.model(inputs)

        # Keep the layer indices used by existing checkpoints while passing lengths.
        features = self.model[:3](inputs)
        encoded = self._encode_attention(encoder, features, input_lengths)
        return self.model[4:](encoded)

    def _encode_attention(
        self,
        encoder: TransformerEncoder | ConformerEncoder,
        features: torch.Tensor,
        input_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        num_frames, batch_size, _ = features.shape
        chunk_size = self.ATTENTION_CHUNK_SIZE
        context = self.ATTENTION_CHUNK_CONTEXT
        # Test batches contain one full session. Limit attention to overlapping
        # chunks, then keep the center of each chunk for one session-wide decode.
        if self.training or batch_size != 1 or num_frames <= chunk_size + 2 * context:
            return encoder(features, input_lengths)

        valid_frames = num_frames if input_lengths is None else int(input_lengths[0])
        chunks = []
        for start in range(0, valid_frames, chunk_size):
            end = min(start + chunk_size, valid_frames)
            context_start = max(start - context, 0)
            context_end = min(end + context, valid_frames)
            encoded = encoder(features[context_start:context_end])
            chunks.append(encoded[start - context_start : end - context_start])

        outputs = torch.cat(chunks, dim=0)
        if valid_frames < num_frames:
            outputs = nn.functional.pad(
                outputs, (0, 0, 0, 0, 0, num_frames - valid_frames)
            )
        return outputs

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs, input_lengths)

        # TDS removes a fixed number of frames. The other encoders preserve time.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=OmegaConf.create(self.hparams.optimizer),
            lr_scheduler_config=OmegaConf.create(self.hparams.lr_scheduler),
        )


class TDSConvCTCModule(CTCModule):
    """Keep the original constructor for the TDS baseline and its checkpoints."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        encoder = OmegaConf.create(
            {
                "_target_": "emg2qwerty.encoders.tds.TDSConvEncoder",
                "block_channels": list(block_channels),
                "kernel_width": kernel_width,
            }
        )
        super().__init__(
            in_features, mlp_features, optimizer, lr_scheduler, decoder, encoder
        )
        self.save_hyperparameters(
            {"block_channels": list(block_channels), "kernel_width": kernel_width}
        )
