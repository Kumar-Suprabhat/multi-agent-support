-- Langfuse gets its own database so its migrations never touch application tables.
CREATE DATABASE langfuse;
CREATE EXTENSION IF NOT EXISTS vector;
