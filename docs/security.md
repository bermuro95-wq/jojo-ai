# Security

## Principles

- Least privilege
- Defense in depth
- No secrets in client-side code
- User data isolation via Row Level Security

## Authentication

Use Supabase Auth (email/password, magic link, OAuth as needed).  
Backend validates JWTs issued by Supabase.

## Authorization

Every table that contains user data has RLS policies that restrict access to `auth.uid() = user_id`.

## Secrets

| Secret                    | Location          |
|---------------------------|-------------------|
| SUPABASE_SERVICE_ROLE_KEY | Backend only      |
| Database connection       | Backend only      |
| Model checkpoint path     | Backend only      |

## Input Validation

- Pydantic models on all endpoints
- File size and type limits on uploads
- Rate limiting (to be enforced)

## Model Safety

- The model generates text; it does not execute code or shell commands
- Tool use (future) must be permissioned and validated
