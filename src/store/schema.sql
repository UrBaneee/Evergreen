-- The four tables from DEV_SPEC §1.1/1.3/1.5/1.6. JSON fields (domain_tags/payload) are stored
-- as serialized JSON in TEXT columns — SQLite has no native array/JSON type, so the application
-- layer is responsible for serializing/deserializing (see src/store/dal.py).

CREATE TABLE IF NOT EXISTS knowledge_items (
    id              TEXT PRIMARY KEY,
    content         TEXT NOT NULL,
    kind            TEXT NOT NULL,
    source_type     TEXT NOT NULL,
    source_ref      TEXT NOT NULL,
    source_excerpt  TEXT NOT NULL,
    owner           TEXT,
    domain_tags     TEXT NOT NULL DEFAULT '[]',
    valid_until     TEXT,
    status          TEXT NOT NULL,
    retrieved_count INTEGER NOT NULL DEFAULT 0,
    cited_count     INTEGER NOT NULL DEFAULT 0,
    last_cited_at   TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    status_changed_at TEXT NOT NULL,
    embedding_id    TEXT
);
CREATE INDEX IF NOT EXISTS idx_items_status ON knowledge_items(status);
CREATE INDEX IF NOT EXISTS idx_items_source_ref ON knowledge_items(source_ref);

CREATE TABLE IF NOT EXISTS review_tasks (
    id           TEXT PRIMARY KEY,
    item_id      TEXT NOT NULL REFERENCES knowledge_items(id),
    review_type  TEXT NOT NULL,
    assignee     TEXT NOT NULL,
    payload      TEXT NOT NULL DEFAULT '{}',
    status       TEXT NOT NULL DEFAULT 'open',
    created_at   TEXT NOT NULL,
    resolved_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_review_tasks_status ON review_tasks(status);
CREATE INDEX IF NOT EXISTS idx_review_tasks_assignee ON review_tasks(assignee);

CREATE TABLE IF NOT EXISTS routing_tickets (
    id                 TEXT PRIMARY KEY,
    question           TEXT NOT NULL,
    domain_tags        TEXT NOT NULL DEFAULT '[]',
    status             TEXT NOT NULL DEFAULT 'open',
    assignee           TEXT,
    resulting_item_id  TEXT REFERENCES knowledge_items(id),
    created_at         TEXT NOT NULL,
    resolved_at        TEXT
);
CREATE INDEX IF NOT EXISTS idx_routing_tickets_status ON routing_tickets(status);

CREATE TABLE IF NOT EXISTS conflict_cases (
    id              TEXT PRIMARY KEY,
    new_item_id     TEXT NOT NULL REFERENCES knowledge_items(id),
    old_item_id     TEXT NOT NULL REFERENCES knowledge_items(id),
    judge_verdict   TEXT NOT NULL,
    judge_rationale TEXT NOT NULL,
    resolution      TEXT NOT NULL DEFAULT 'pending',
    created_at      TEXT NOT NULL,
    resolved_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_conflict_cases_resolution ON conflict_cases(resolution);
