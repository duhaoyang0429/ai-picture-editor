"""服务端绑定工具的整画布前置条件。检查提交时，调用者必须先锁住会话行。"""

import hashlib

from app.layers import LayerDocument
from app.models import EditSession


def document_key(document: LayerDocument) -> str:
    return hashlib.sha256(document.model_dump_json().encode()).hexdigest()


async def snapshot(record: EditSession) -> dict:
    from app.services import selections

    selected = await selections.get(record.id, record.revision)
    return {
        "revision": record.revision,
        "asset_id": str(record.current_asset_id),
        "document_key": document_key(LayerDocument.model_validate(record.document)),
        "mask_asset_id": (selected or {}).get("mask_asset_id"),
    }
