# MediExplain Frontend

React, TypeScript, Vite, Tailwind CSS, shadcn/ui-compatible configuration, Recharts, and Lucide React.

## Requirements

- Node.js 20.19+ or 22.12+ (Node.js 24 is also supported by current Vite releases)
- npm

## Install

From this directory:

    npm install
    Copy-Item .env.example .env

The environment file points to the local FastAPI service. This scaffold does not call the API yet.

## Start the development server

    npm run dev

Vite serves the app at http://127.0.0.1:5173.

## Verify

    npm run typecheck
    npm run build

The component directories and aliases are ready for later stages. Dashboard pages and API integration have not been added.
