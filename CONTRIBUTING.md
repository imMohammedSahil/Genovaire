# Contributing to Genovaire

Thank you for your interest in contributing to Genovaire.

## Getting Started

1. Fork the repository and clone your fork.
2. Create a feature branch from `next` (active development branch):
   ```bash
   git checkout -b feat/your-change next
   ```
3. Set up the backend and frontend locally:
   ```bash
   # Backend (Python 3.11+)
   pip install -r requirements.txt
   uvicorn backend.app.main:app --reload --port 8000

   # Frontend (Node.js 18+)
   npm --prefix frontend install
   npm --prefix frontend run dev
   ```

## Before Opening a Pull Request

Run the checks relevant to your change:

```bash
# Backend tests
pytest backend/tests

# Frontend type-check & production build
npx tsc -p frontend/tsconfig.json --noEmit
npm --prefix frontend run build
```

## Guidelines

- Keep pull requests focused on a single logical change.
- Follow existing TypeScript/React conventions in `frontend/src/` and Python conventions in `backend/` and `ml/`.
- Do not commit datasets, raw patient data, local secrets, or generated cache artifacts.
- Update documentation (`README.md`) when changing API contracts, model architecture, or setup commands.
- Clearly note whether ML or benchmark changes were re-evaluated on the existing validation splits.

## Research Disclaimer

Genovaire is a research and educational platform for Cancer of Unknown Primary (CUP) analysis. Contributions must not introduce claims of clinical diagnosis or regulatory approval.
