# AI-Ring-Server (PRIVATE Core Backend)

The private core backend server for the **AI Ring** 3-part ecosystem:
1. **`AI-Ring`** (Android User App) — Public/Release app users install on their phones.
2. **`AI-Ring-Plugin`** (Universal AI Agent Plugin) — Public MCP/SDK plugin users drop into PARADOX-AI, Antigravity, Claude Code, Codex, Cursor, etc.
3. **`AI-Ring-Server`** *(This Repo — PRIVATE)* — Your core backend relay, Firebase Firestore security rules/indexes, and token-scoped routing engine.

## Structure
```text
AI-Ring-Server/
├── server.py                  # Token-authenticated Relay API (aiohttp, portable storage layer)
├── core/
│   └── aicall_sdk.py          # Core P2P WebRTC + Firestore signaling engine
├── firebase/
│   ├── firestore.rules        # Spark Free Plan production security rules
│   ├── firestore.indexes.json # Composite indexes
│   ├── firebase.json
│   └── .firebaserc.example
├── Dockerfile                 # Deploy anywhere (Render, Railway, Fly.io, VPS, Local Docker)
├── requirements.txt
└── .env.example
```

## Run Locally
```bash
pip install -r requirements.txt
cp .env.example .env
# Place your serviceAccountKey.json locally (strictly gitignored!)
python server.py
```

## Deploy with Docker
```bash
docker build -t ai-ring-server .
docker run -p 8787:8787 \
  -e AIRING_SERVICE_ACCOUNT=/secrets/serviceAccountKey.json \
  -e FIRESTORE_DATABASE_ID="(default)" \
  -v $(pwd)/serviceAccountKey.json:/secrets/serviceAccountKey.json:ro \
  ai-ring-server
```

## Deploy Firebase Rules
```bash
cd firebase
cp .firebaserc.example .firebaserc
npx firebase-tools deploy --only firestore:rules,firestore:indexes
```
