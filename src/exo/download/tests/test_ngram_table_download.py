"""A card's ``ngram_table``: only the files of that repo that hold its n-gram table are
downloaded with the model, and they don't count as a download of that repo."""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from exo.download import store
from exo.download.hub import RepoFile
from exo.download.store import Manifest
from exo.download.tests.fake_hub import (
    FakeHub,
    FakeRepo,
    content_for,
    model_repo_files,
)
from exo.download.tests.harness import DownloadNode, card_for, expected_files
from exo.shared.types.common import ModelId
from exo.shared.types.memory import Memory
from exo.shared.types.worker.downloads import (
    DownloadCompleted,
    DownloadFailed,
    DownloadPending,
)

MODEL = "fake-org/tiny-4bit"
TABLE = "fake-org/tiny-8bit"
NGRAM = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
# The files holding the table: the first also holds trunk tensors
TABLE_FILES = ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors")


def _table_repo_files() -> dict[str, bytes]:
    shards = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    weight_map = {
        "language_model.model.embed_tokens.weight": shards[0],
        f"{NGRAM}.shards.0.weight": shards[0],
        f"{NGRAM}.shards.0.scales": shards[0],
        f"{NGRAM}.shards.1.weight": shards[1],
        f"{NGRAM}.shards.1.scales": shards[1],
        # the MTP head's table is not read from another repo
        "mtp.layers.0.ple.ple_embedding.ngram_embedding.shards.0.weight": shards[2],
        "language_model.model.layers.0.mlp.gate.weight": shards[2],
    }
    files = model_repo_files(TABLE, shards=3)
    files["model.safetensors.index.json"] = json.dumps(
        {"metadata": {}, "weight_map": weight_map}
    ).encode()
    files["model-00003-of-00003.safetensors"] = content_for("trunk", 300_000)
    return files


@pytest.fixture
async def hub() -> AsyncIterator[FakeHub]:
    async with FakeHub() as hub:
        yield hub


async def test_only_the_files_holding_the_ngram_table_are_downloaded(
    hub: FakeHub, tmp_path: Path
) -> None:
    model = hub.add_repo(FakeRepo(MODEL, model_repo_files(MODEL)))
    table = hub.add_repo(FakeRepo(TABLE, _table_repo_files()))
    card = card_for(model).model_copy(update={"ngram_table": TABLE})
    async with DownloadNode(hub, tmp_path, [card, card_for(table)]) as node:
        await node.start_download(MODEL)
        await node.wait_for(MODEL, DownloadCompleted, timeout=15, fail_fast=True)
        assert node.files_on_disk(MODEL) == expected_files(model)
        wanted = (*TABLE_FILES, "model.safetensors.index.json", "config.json")
        assert node.files_on_disk(TABLE) == {
            path: content
            for path, content in expected_files(table).items()
            if path in wanted
        }
        assert hub.body_bytes(TABLE, "model-00003-of-00003.safetensors") == 0
        assert store.find_complete(ModelId(MODEL), card) is not None
        # The table repo itself is not downloaded: launching it fetches the rest
        assert store.find_complete(ModelId(TABLE)) is None
        assert store.find_ngram_table(ModelId(TABLE)) is not None

        await node.start_download(TABLE)
        await node.wait_for(TABLE, DownloadCompleted, timeout=15, fail_fast=True)
        assert node.files_on_disk(TABLE) == expected_files(table)
        assert store.find_complete(ModelId(TABLE)) is not None
        # and the model still finds its table there
        assert store.find_complete(ModelId(MODEL), card) is not None


async def test_the_model_is_not_complete_without_its_ngram_table(
    hub: FakeHub, tmp_path: Path
) -> None:
    model = hub.add_repo(FakeRepo(MODEL, model_repo_files(MODEL)))
    hub.add_repo(FakeRepo(TABLE, _table_repo_files()))
    plain = card_for(model)
    card = plain.model_copy(update={"ngram_table": TABLE})
    async with DownloadNode(hub, tmp_path, [plain]) as node:
        await node.start_download(MODEL)
        await node.wait_for(MODEL, DownloadCompleted, timeout=15, fail_fast=True)
        assert store.find_complete(ModelId(MODEL), plain) is not None
        assert store.find_complete(ModelId(MODEL), card) is None


async def test_a_repo_without_an_ngram_table_fails_the_download(
    hub: FakeHub, tmp_path: Path
) -> None:
    model = hub.add_repo(FakeRepo(MODEL, model_repo_files(MODEL)))
    other = "fake-org/no-table"
    hub.add_repo(FakeRepo(other, model_repo_files(other)))
    card = card_for(model).model_copy(update={"ngram_table": other})
    async with DownloadNode(hub, tmp_path, [card]) as node:
        await node.start_download(MODEL)
        await node.wait_for(MODEL, DownloadFailed, timeout=15)
        assert "no n-gram table" in node.failures(MODEL)[0].error_message


def _table_wanted(table: FakeRepo) -> dict[str, bytes]:
    wanted = (*TABLE_FILES, "model.safetensors.index.json", "config.json")
    return {p: c for p, c in expected_files(table).items() if p in wanted}


async def test_a_pending_download_of_the_table_repo_is_left_as_it_is(
    hub: FakeHub, tmp_path: Path
) -> None:
    model = hub.add_repo(FakeRepo(MODEL, model_repo_files(MODEL)))
    table = hub.add_repo(FakeRepo(TABLE, _table_repo_files()))
    card = card_for(model).model_copy(update={"ngram_table": TABLE})
    async with DownloadNode(hub, tmp_path, [card, card_for(table)]) as node:
        # a download of the whole table repo, started and stopped before any file
        pending = Manifest(
            repo=TABLE,
            commit=table.main.sha,
            files=[
                RepoFile(
                    path=path,
                    size=blob.size,
                    sha256=blob.sha256 if blob.lfs else None,
                    git_sha1=blob.git_sha1,
                )
                for path, blob in sorted(table.main.files.items())
            ],
        )
        table_dir = node.models_dir / ModelId(TABLE).normalize()
        store.write_manifest(table_dir, pending)

        await node.start_download(MODEL)
        done = await node.wait_for(
            MODEL, DownloadCompleted, timeout=15, fail_fast=True
        )
        assert isinstance(done, DownloadCompleted)
        assert node.files_on_disk(TABLE) == _table_wanted(table)
        assert hub.body_bytes(TABLE, "model-00003-of-00003.safetensors") == 0
        assert store.read_manifest(table_dir) == pending
        assert store.find_ngram_table(ModelId(TABLE)) == table_dir
        assert store.find_complete(ModelId(MODEL), card) is not None
        on_disk = [*node.files_on_disk(MODEL).values(), *_table_wanted(table).values()]
        assert done.total.in_bytes == sum(len(c) for c in on_disk)

        await node.start_download(TABLE)
        await node.wait_for(TABLE, DownloadCompleted, timeout=15, fail_fast=True)
        assert node.files_on_disk(TABLE) == expected_files(table)
        assert store.find_complete(ModelId(TABLE)) is not None


async def test_a_model_missing_its_table_reports_the_table_as_still_to_download(
    hub: FakeHub, tmp_path: Path
) -> None:
    model = hub.add_repo(FakeRepo(MODEL, model_repo_files(MODEL)))
    table = hub.add_repo(FakeRepo(TABLE, _table_repo_files()))
    plain = card_for(model)
    table_bytes = sum(len(c) for c in _table_wanted(table).values())
    card = plain.model_copy(
        update={
            "ngram_table": TABLE,
            "storage_size": Memory.from_bytes(
                plain.storage_size.in_bytes + table_bytes
            ),
        }
    )
    async with DownloadNode(hub, tmp_path, [plain]) as node:
        await node.start_download(MODEL)
        await node.wait_for(MODEL, DownloadCompleted, timeout=15, fail_fast=True)
    async with DownloadNode(hub, tmp_path, [card]) as node:
        status = await node.wait_for(MODEL, DownloadPending, timeout=15)
        assert isinstance(status, DownloadPending)
        model_bytes = sum(len(c) for c in node.files_on_disk(MODEL).values())
        assert status.downloaded.in_bytes == model_bytes
        assert status.total == card.storage_size
        assert status.downloaded.in_bytes < status.total.in_bytes


async def test_a_table_left_after_deleting_the_model_is_counted_once(
    hub: FakeHub, tmp_path: Path
) -> None:
    model = hub.add_repo(FakeRepo(MODEL, model_repo_files(MODEL)))
    table = hub.add_repo(FakeRepo(TABLE, _table_repo_files()))
    plain = card_for(model)
    table_bytes = sum(len(c) for c in _table_wanted(table).values())
    card = plain.model_copy(
        update={
            "ngram_table": TABLE,
            "storage_size": Memory.from_bytes(
                plain.storage_size.in_bytes + table_bytes
            ),
        }
    )
    async with DownloadNode(hub, tmp_path, [card]) as node:
        await node.start_download(MODEL)
        await node.wait_for(MODEL, DownloadCompleted, timeout=15, fail_fast=True)
        await node.delete(MODEL)
        await node.wait_for(MODEL, DownloadPending, timeout=15)
        assert node.files_on_disk(MODEL) == {}
        assert node.files_on_disk(TABLE) == _table_wanted(table)
    async with DownloadNode(hub, tmp_path, [card]) as node:
        status = await node.wait_for(MODEL, DownloadPending, timeout=15)
        assert isinstance(status, DownloadPending)
        assert status.total == card.storage_size
        assert status.downloaded.in_bytes == table_bytes
