-- ============================================================================
-- Александра: схема базы данных Supabase (Postgres, бюджет 500 МБ)
-- Храним только метаданные мозга, обезличенную память и текст диалогов.
-- Бинарники, веса моделей и пользовательские файлы сюда не пишутся.
-- ============================================================================

create extension if not exists pgcrypto with schema extensions;
create extension if not exists vector with schema extensions;

-- ----------------------------------------------------------------------------
-- 1. Реестр артефактов мозга (ссылки на файлы в Supabase Storage)
-- ----------------------------------------------------------------------------
create table if not exists public.brain_registry (
    id uuid primary key default gen_random_uuid(),
    artifact_type text not null check (artifact_type in ('model', 'adapter', 'router', 'vector', 'corpus', 'schema')),
    name text not null,
    version text not null,
    storage_bucket text not null,
    storage_path text not null,
    sha256 text not null,
    size_bytes bigint not null check (size_bytes >= 0),
    quantization text,
    runtime text,
    is_active boolean not null default false,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    unique (artifact_type, name, version, storage_path)
);

create index if not exists idx_brain_registry_active
    on public.brain_registry (artifact_type, name) where is_active = true;

-- ----------------------------------------------------------------------------
-- 2. Метаданные RAG-чанков (сами тексты и векторы лежат в Storage)
-- ----------------------------------------------------------------------------
create table if not exists public.rag_metadata (
    id uuid primary key default gen_random_uuid(),
    chunk_uid text not null unique,
    source_url text,
    source_title text,
    category text not null,
    language text not null default 'ru',
    content_hash text not null,
    token_count integer not null default 0,
    vector_index_path text,
    vector_offset bigint,
    is_active boolean not null default true,
    created_at timestamptz not null default now()
);

create index if not exists idx_rag_metadata_category on public.rag_metadata (category);
create index if not exists idx_rag_metadata_hash on public.rag_metadata (content_hash);

-- ----------------------------------------------------------------------------
-- 3. Обезличенная память о предпочтениях (без ПДн)
-- ----------------------------------------------------------------------------
create table if not exists public.agent_memory (
    id uuid primary key default gen_random_uuid(),
    device_hash text not null,
    memory_key text not null,
    memory_value jsonb not null,
    category text not null default 'preference',
    confidence numeric(4,3) not null default 0.800 check (confidence between 0 and 1),
    updated_at timestamptz not null default now(),
    unique (device_hash, memory_key)
);

create index if not exists idx_agent_memory_device on public.agent_memory (device_hash);

-- ----------------------------------------------------------------------------
-- 4. Диалоги и сообщения (без вложений)
-- ----------------------------------------------------------------------------
create table if not exists public.chats (
    id uuid primary key default gen_random_uuid(),
    device_hash text not null,
    title text not null default 'Новый диалог',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_chats_device_updated on public.chats (device_hash, updated_at desc);

create table if not exists public.messages (
    id uuid primary key default gen_random_uuid(),
    chat_id uuid not null references public.chats(id) on delete cascade,
    role text not null check (role in ('user', 'assistant', 'system')),
    content_text text not null,
    intent text,
    tools_used jsonb not null default '[]'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_messages_chat_created on public.messages (chat_id, created_at);

-- ----------------------------------------------------------------------------
-- 5. Лог вызовов открытых API (без сырых ПДн)
-- ----------------------------------------------------------------------------
create table if not exists public.api_call_log (
    id bigserial primary key,
    device_hash text,
    api_id text not null,
    intent text,
    status_code integer,
    latency_ms integer,
    ok boolean not null default false,
    error_code text,
    created_at timestamptz not null default now()
);

create index if not exists idx_api_call_log_created on public.api_call_log (created_at desc);
create index if not exists idx_api_call_log_api on public.api_call_log (api_id);

-- ----------------------------------------------------------------------------
-- 6. Обратная связь и правки ответов
-- ----------------------------------------------------------------------------
create table if not exists public.feedback (
    id uuid primary key default gen_random_uuid(),
    message_id uuid references public.messages(id) on delete set null,
    device_hash text,
    rating smallint not null check (rating in (-1, 0, 1)),
    correction_text text,
    anonymized boolean not null default true,
    created_at timestamptz not null default now()
);

create index if not exists idx_feedback_created on public.feedback (created_at desc);

-- ----------------------------------------------------------------------------
-- 7. Очередь обезличенных пар для дообучения роутера и стиля
-- ----------------------------------------------------------------------------
create table if not exists public.training_export_queue (
    id uuid primary key default gen_random_uuid(),
    source_message_id uuid references public.messages(id) on delete set null,
    intent text,
    anonymized_messages jsonb not null,
    status text not null default 'pending' check (status in ('pending', 'exported', 'rejected')),
    created_at timestamptz not null default now(),
    exported_at timestamptz
);

create index if not exists idx_training_queue_status on public.training_export_queue (status, created_at);

-- ----------------------------------------------------------------------------
-- 8. Отложенные задачи и напоминания
-- ----------------------------------------------------------------------------
create table if not exists public.tasks_queue (
    id uuid primary key default gen_random_uuid(),
    device_hash text not null,
    task_type text not null,
    payload jsonb not null default '{}'::jsonb,
    scheduled_at timestamptz not null,
    status text not null default 'queued' check (status in ('queued', 'done', 'failed')),
    created_at timestamptz not null default now()
);

create index if not exists idx_tasks_queue_due on public.tasks_queue (status, scheduled_at);

-- ----------------------------------------------------------------------------
-- 9. Триггер обновления updated_at
-- ----------------------------------------------------------------------------
create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists trg_chats_updated_at on public.chats;
create trigger trg_chats_updated_at
    before update on public.chats
    for each row execute function public.set_updated_at();

drop trigger if exists trg_agent_memory_updated_at on public.agent_memory;
create trigger trg_agent_memory_updated_at
    before update on public.agent_memory
    for each row execute function public.set_updated_at();

-- ----------------------------------------------------------------------------
-- 10. RLS: доступ к таблицам только через бэкенд с service_role
-- ----------------------------------------------------------------------------
alter table public.brain_registry enable row level security;
alter table public.rag_metadata enable row level security;
alter table public.agent_memory enable row level security;
alter table public.chats enable row level security;
alter table public.messages enable row level security;
alter table public.api_call_log enable row level security;
alter table public.feedback enable row level security;
alter table public.training_export_queue enable row level security;
alter table public.tasks_queue enable row level security;

-- Политики для service_role (бэкенд Александры); anon-клиент напрямую не пишет.
drop policy if exists "service_role_all_brain_registry" on public.brain_registry;
create policy "service_role_all_brain_registry"
    on public.brain_registry for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_rag_metadata" on public.rag_metadata;
create policy "service_role_all_rag_metadata"
    on public.rag_metadata for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_agent_memory" on public.agent_memory;
create policy "service_role_all_agent_memory"
    on public.agent_memory for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_chats" on public.chats;
create policy "service_role_all_chats"
    on public.chats for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_messages" on public.messages;
create policy "service_role_all_messages"
    on public.messages for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_api_call_log" on public.api_call_log;
create policy "service_role_all_api_call_log"
    on public.api_call_log for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_feedback" on public.feedback;
create policy "service_role_all_feedback"
    on public.feedback for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_training_queue" on public.training_export_queue;
create policy "service_role_all_training_queue"
    on public.training_export_queue for all
    to service_role using (true) with check (true);

drop policy if exists "service_role_all_tasks_queue" on public.tasks_queue;
create policy "service_role_all_tasks_queue"
    on public.tasks_queue for all
    to service_role using (true) with check (true);

-- ----------------------------------------------------------------------------
-- 11. Бакеты Supabase Storage под «мозг» (1 ГБ)
-- Если SQL-схема storage недоступна в редакторе — создать эти 5 бакетов
-- вручную в разделе Storage. Пользовательские файлы и картинки не храним.
-- ----------------------------------------------------------------------------
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values
    ('brain-models', 'brain-models', false, 524288000, array['application/octet-stream', 'application/x-gzip']),
    ('brain-adapters', 'brain-adapters', false, 134217728, array['application/octet-stream', 'application/json']),
    ('brain-rag-corpus', 'brain-rag-corpus', false, 134217728, array['application/gzip', 'application/json', 'text/markdown']),
    ('brain-vectors', 'brain-vectors', false, 134217728, array['application/octet-stream']),
    ('brain-routing', 'brain-routing', false, 52428800, array['application/json', 'application/yaml', 'text/plain'])
on conflict (id) do nothing;

-- ----------------------------------------------------------------------------
-- 12. Очистка старых логов и сообщений для удержания бюджета 500 МБ
-- ----------------------------------------------------------------------------
create or replace function public.prune_old_data(days_keep integer default 90)
returns void
language plpgsql
as $$
begin
    delete from public.api_call_log where created_at < now() - make_interval(days => days_keep);
    delete from public.training_export_queue
        where status = 'exported' and exported_at < now() - make_interval(days => days_keep);
    delete from public.messages
        where created_at < now() - make_interval(days => days_keep)
          and chat_id in (
              select id from public.chats
              where updated_at < now() - make_interval(days => days_keep)
          );
    delete from public.chats
        where updated_at < now() - make_interval(days => days_keep)
          and not exists (select 1 from public.messages m where m.chat_id = chats.id);
end;
$$;

-- ----------------------------------------------------------------------------
-- 13. Контроль размера БД (проверка бюджета 500 МБ)
-- ----------------------------------------------------------------------------
create or replace view public.db_budget_check as
select
    current_database() as db_name,
    pg_size_pretty(pg_database_size(current_database())) as used_size,
    round(pg_database_size(current_database()) / 1024.0 / 1024.0, 2) as used_mb,
    500 as limit_mb,
    round(500 - pg_database_size(current_database()) / 1024.0 / 1024.0, 2) as remaining_mb;
