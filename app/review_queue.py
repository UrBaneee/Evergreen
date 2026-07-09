"""DEV_SPEC Phase 4.2 — the review queue page.

Shows pending_review items grouped by assignee; the confirm path is a single click (DEV_SPEC
acceptance criterion). Rejecting requires picking a reason, which is stored in a ReviewTask
(review_type=intake, status=dismissed) for a paper trail — the confirm path doesn't force a
ReviewTask to be created (no need to leave a trace for every simple confirmation), but a rejection
must always be traceable to a reason.

Run it:
  streamlit run app/review_queue.py
"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.entities import ReviewTask, ReviewTaskStatus, ReviewType  # noqa: E402
from src.models.state_machine import ItemStatus  # noqa: E402
from src.store import dal  # noqa: E402
from src.store.db import connect  # noqa: E402

st.set_page_config(page_title="Evergreen · Review Queue", layout="wide")

REJECT_REASONS = [
    "Not durable knowledge (chit-chat / one-off)",
    "Inaccurate or misattributed",
    "Duplicate of existing active item",
    "Too vague to be useful as stated",
    "Other",
]


@st.cache_resource
def get_conn():
    return connect()


def confirm(conn, item_id: str, edited_content: str | None = None):
    if edited_content is not None:
        conn.execute("UPDATE knowledge_items SET content=?, source_excerpt=? WHERE id=?",
                     (edited_content, edited_content[:200], item_id))
        conn.commit()
    dal.transition_item_status(conn, item_id, ItemStatus.ACTIVE)


def reject(conn, item_id: str, reason: str):
    dal.transition_item_status(conn, item_id, ItemStatus.REJECTED)
    dal.create_review_task(conn, ReviewTask(
        id=f"rt-intake-{item_id}", item_id=item_id, review_type=ReviewType.INTAKE,
        assignee="system", payload={"reason": reason}, status=ReviewTaskStatus.DISMISSED,
    ))


conn = get_conn()
st.title("Evergreen · Review Queue")

pending = dal.list_items(conn, statuses={ItemStatus.PENDING_REVIEW})
st.caption(f"{len(pending)} candidates awaiting confirmation")

by_owner: dict[str, list] = {}
for item in pending:
    by_owner.setdefault(item.owner or "(unassigned)", []).append(item)

for owner in sorted(by_owner):
    items = by_owner[owner]
    st.header(f"{owner} ({len(items)})")
    for item in items:
        with st.container(border=True):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(item.content)
                st.caption(f"{item.id} · kind={item.kind.value} · tags={item.domain_tags} · "
                           f"valid_until={item.valid_until or 'none'} · source={item.source_ref}")
            with col2:
                if st.button("✅ Confirm", key=f"confirm-{item.id}"):
                    confirm(conn, item.id)
                    st.rerun()

            with st.expander("Edit before confirming"):
                edited = st.text_area("Content", value=item.content, key=f"edit-{item.id}", label_visibility="collapsed")
                if st.button("Save & Confirm", key=f"save-{item.id}"):
                    confirm(conn, item.id, edited_content=edited)
                    st.rerun()

            with st.expander("Reject"):
                reason = st.selectbox("Reason", REJECT_REASONS, key=f"reason-{item.id}")
                if st.button("❌ Reject", key=f"reject-{item.id}"):
                    reject(conn, item.id, reason)
                    st.rerun()

if not pending:
    st.success("No items pending review.")
