

----Backend -----

app/
├── __init__.py
├── main.py                  # Application entry point
|
├── apis/
│   ├── middleware.py        # Middleware logic (auth, logging, etc.)
│   ├── route.py             # API router aggregator
│   └── routes/
│       ├── auth.py          # Authentication APIs
│       ├── configs.py       # Config APIs
│       ├── role.py          # Role management APIs
│       ├── default.py       # Health/default endpoints
│       └── agent.py         # RAG/Agent APIs
|
├── data/                   # Input documents / knowledge base
|
├── configs/
|   |__init__.py
│   ├── db.py               # Database configuration
│   ├── setting_env.py      # Environment variables
│   └── setting_llm.py      # LLM setup (Groq/OpenAI/Ollama)
|
├── models/
|   |__init__.py
│   └── model.py            # DB models
|
├── schemas/
|   |__init__.py
│   └── schema.py           # Request/response schemas
|
├── services/
|   |__init__.py
│   ├── auth_service.py     # Authentication logic
│   ├── confige_service.py  # Config management
│   ├── role_service.py     # Role logic
│   └── agent_service.py    # RAG + Agent logic
|
├── utils/
|   |__init__.py
│   ├── logs.py             # Logging utilities
│   ├── logger.py           # Logger setup
│   ├── util.py             # Common helpers
│   └── xyz.py              # Custom utilities
|
├── requirements.txt
└── README.md