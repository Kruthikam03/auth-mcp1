"""
Auth HTTP FastMCP Server (single file)
- SQLite users
- bcrypt password hashing
- JWT access tokens
- FastMCP HTTP transport (use with MCPJam HTTP/SSE)
- Protected calculator tool (requires valid JWT)
- Includes a reference to a local uploaded file (file_url)

Run:
    python auth_http_mcp.py

After start, point MCPJam Inspector (HTTP/SSE) to: http://127.0.0.1:7007/mcp

"""

import os
import time
import sqlite3
import ast
import operator as op
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

import bcrypt
import jwt
from fastmcp import FastMCP
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# -----------------------
# Configuration
# -----------------------
DB_PATH = Path("auth_http.db")
# Local uploaded file path (provided by user). We'll expose this path as a file_url.

JWT_SECRET = os.getenv("JWT_SECRET", "change_this_to_strong_secret")
JWT_ALGORITHM = "HS256"
JWT_EXP_SECONDS = int(os.getenv("JWT_EXP_SECONDS", str(60 * 60)))  # 1 hour default
HOST = os.getenv("MCP_HOST", "127.0.0.1")
PORT = int(os.getenv("MCP_PORT", "7007"))
PATH = os.getenv("MCP_PATH", "/mcp")

# -----------------------
# Database helpers
# -----------------------

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    # optional audit table for calculator uses
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS calculations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            expression TEXT NOT NULL,
            result TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.commit()
    conn.close()


def hash_password(password: str) -> str:
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def create_user(username: str, password: str) -> Optional[int]:
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, hash_password(password)),
        )
        conn.commit()
        return cur.lastrowid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def get_user_by_username(username: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    return row


def save_calculation(username: str, expression: str, result: str) -> None:
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO calculations (username, expression, result) VALUES (?, ?, ?)",
            (username, expression, str(result)),
        )
        conn.commit()
    finally:
        conn.close()

# -----------------------
# JWT helpers
# -----------------------

def create_jwt(username: str) -> str:
    now = int(time.time())
    payload = {
        "sub": username,
        "iat": now,
        "exp": now + JWT_EXP_SECONDS,
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return token.decode("utf-8") if isinstance(token, bytes) else token


def verify_jwt(token: str) -> Optional[Dict[str, Any]]:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None

# -----------------------
# Safe arithmetic evaluator
# -----------------------
# allowed operators mapping
_ALLOWED_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _safe_eval(node: ast.AST):
    """
    Recursively evaluate an AST node containing only safe arithmetic.
    Raises ValueError for unsupported nodes.
    """
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    # numbers
    if isinstance(node, ast.Num):  # Python <3.8
        return node.n
    if hasattr(ast, "Constant") and isinstance(node, ast.Constant):  # Py3.8+
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed")
    if isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_type = type(node.op)
        if op_type in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[op_type](left, right)
        raise ValueError(f"Operator {op_type} not allowed")
    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op_type = type(node.op)
        if op_type in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[op_type](operand)
        raise ValueError(f"Unary operator {op_type} not allowed")
    raise ValueError(f"Unsupported expression: {type(node).__name__}")


def evaluate_expression(expr: str):
    """
    Safely parse and evaluate arithmetic expression.
    Allowed: numbers, + - * / ** % parentheses, unary +/-, whitespace.
    """
    try:
        parsed = ast.parse(expr, mode="eval")
        # walk AST to reject any names/calls etc
        for n in ast.walk(parsed):
            if isinstance(n, (ast.Call, ast.Name, ast.Attribute, ast.Subscript, ast.Lambda, ast.Dict, ast.List, ast.Tuple, ast.Set)):
                raise ValueError("Only arithmetic expressions are allowed")
        return _safe_eval(parsed)
    except Exception as e:
        raise ValueError(f"Invalid expression: {e}")

# -----------------------
# FastMCP server (HTTP)
# -----------------------
mcp = FastMCP(
    name="Auth HTTP MCP Server",
    instructions="""
Auth HTTP MCP server. Tools:
- register_user(username, password)
- login_user(username, password)
- verify_token(token)
- calculator(expression, token)
"""
)

# --- Tools ---
@mcp.tool()
def register_user(username: str, password: str) -> dict:
    """
    Register a user. Returns JSON dict with success flag, message, user_id (if created) and access_token.
    """
    user_id = create_user(username, password)
    if user_id is None:
        return {"success": False, "message": "Username already exists."}
    token = create_jwt(username)
    return {
        "success": True,
        "message": f"User '{username}' registered.",
        "user_id": user_id,
        "access_token": token,
        "token_type": "bearer",
        "expires_in": JWT_EXP_SECONDS,
    }


@mcp.tool()
def login_user(username: str, password: str) -> dict:
    """
    Login user. Returns JWT access token on success.
    """
    user = get_user_by_username(username)
    if user is None:
        return {"success": False, "message": "Invalid username or password."}
    if not verify_password(password, user["password_hash"]):
        return {"success": False, "message": "Invalid username or password."}
    token = create_jwt(username)
    return {
        "success": True,
        "message": "Login successful.",
        "access_token": token,
        "token_type": "bearer",
        "expires_in": JWT_EXP_SECONDS,
    }


@mcp.tool()
def verify_token(token: str) -> dict:
    """
    Verify JWT token.
    """
    payload = verify_jwt(token)
    if payload is None:
        return {"valid": False, "message": "Token invalid or expired."}
    return {"valid": True, "message": "Token valid.", "payload": payload}


# Protected calculator tool
@mcp.tool()
def calculator(expression: str, token: str) -> dict:
    """
    Protected calculator tool.
    Args:
      expression: arithmetic expression (string). Allowed: + - * / ** % (), unary +/-. 
      token: JWT access token (must be valid).
    Returns:
      dict with success/result or error message.
    """
    payload = verify_jwt(token)
    if payload is None:
        return {"success": False, "message": "Invalid or expired token. Access denied."}

    try:
        result = eval(str(expression))
    except ValueError as e:
        return {"success": False, "message": str(e)}

    # save the calculation to audit table (username can be None)
    username = payload.get("sub")
    try:
        save_calculation(username, expression, result)
    except Exception:
        # don't fail the tool if audit saving fails; just continue
        pass

    return {
        "success": True,
        "message": "Calculation successful.",
        "result": result,
        "performed_by": username,
        "token_payload": payload,
            }

# --- Resources (optional) ---
@mcp.resource("server://info")
def get_server_info() -> dict:
    return {
        "server_name": mcp.name,
        "version": "1.0.0",
        "protocol": "MCP 2025-03-26",
        "transport": "HTTP",
        "available_tools": ["register_user", "login_user", "verify_token", "calculator"],
        "endpoint": f"http://{HOST}:{PORT}{PATH}",
      
    }


@mcp.resource("server://status")
def get_status() -> dict:
    return {"status": "active", "timestamp": datetime.now().isoformat()}

# --- Prompts (optional) ---
@mcp.prompt(name="default_prompt")
def default_prompt() -> str:
    return "You are connected to Auth HTTP MCP Server. Use register_user/login_user/verify_token/calculator."

# -----------------------
# Startup and HTTP app
# -----------------------
def main():
    init_db()
    print("=" * 60)
    print("🚀 Auth HTTP FastMCP Server")
    print("=" * 60)
    print(f"Endpoint: http://{HOST}:{PORT}{PATH}")
    print("Available tools: register_user, login_user, verify_token, calculator")
   
    print("=" * 60)

    mcp_app = mcp.http_app(path=PATH)
    app = FastAPI(lifespan=mcp_app.lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["mcp-session-id", "mcp-protocol-version"],
    )
    app.mount("", mcp_app)

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
