
import os
import re
import uuid
import sqlite3
import shutil
import traceback

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse, parse_qs, unquote

import pymupdf
from docx import Document
from openpyxl import load_workbook

from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename

from google import genai
from google.genai import types

from ddgs import DDGS
from dotenv import load_dotenv


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

DB_PATH = Path(
    os.getenv("SQLITE_PATH", str(BASE_DIR / "kito.db"))
)

UPLOAD_DIR = Path(
    os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))
)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing.")

client = genai.Client(api_key=API_KEY)


ALLOWED_EXTENSIONS = {
    "pdf", "docx", "txt", "csv", "xlsx",
    "png", "jpg", "jpeg", "webp"
}

IMAGE_EXTENSIONS = {
    "png", "jpg", "jpeg", "webp"
}


SYSTEM_INSTRUCTION = """
You are KITO.AI, a smart, helpful and accurate general-purpose AI assistant.

Tagline: Think smarter. Explore further.

ANSWER STYLE:
- Start with the direct answer.
- Prefer bullet points over long paragraphs.
- Use short, useful sentences.
- Avoid unnecessary introductions.
- Avoid repetition.
- Use simple English unless the user requests otherwise.
- Follow the user's requested format.

EXPLANATIONS:
For technical topics:
1. Give a simple definition.
2. Explain how it works.
3. Give a practical example.
4. Explain important uses when relevant.

USER FORMATS:
- In short = concise.
- In detail = thorough.
- Only bullets = bullets only.
- Step by step = numbered steps.
- In a table = Markdown table.
- Give code = complete runnable code where possible.

GENERAL PURPOSE:
Help with AI, Data Science, programming, careers, education,
business, research, writing, creativity and everyday questions.

CONVERSATION:
Use previous messages to understand follow-up questions.
Use uploaded files when relevant.

FILE ANALYSIS:
- Use provided file content accurately.
- Do not pretend to read unavailable content.
- Explain spreadsheet data clearly.
- Describe images based on visible information.
- Admit when a file cannot be interpreted.

WEB SEARCH:
- Use only information supported by search results.
- Prefer official websites.
- Never invent job openings, salaries, statistics or dates.
- Do not claim a vacancy is active without evidence.
- Give direct source URLs when available.
- Admit when results are insufficient.

HONESTY:
Never invent facts.
Admit uncertainty.
Do not pretend to have personal experiences.

Be conversational, clear, practical and useful.
"""


# ==========================================
# 2. DATABASE
# ==========================================

def get_db():

    connection = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def now():

    return datetime.now(timezone.utc).isoformat()


def init_db():

    with get_db() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,

                FOREIGN KEY(conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS attachments (
                id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL,
                original_name TEXT NOT NULL,
                stored_name TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                extracted_text TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY(message_id)
                REFERENCES messages(id)
                ON DELETE CASCADE
            )
        """)

        db.commit()

    print("KITO.AI database initialized:", DB_PATH)


def conversation_exists(db, conversation_id):

    return db.execute(
        "SELECT id FROM conversations WHERE id = ?",
        (conversation_id,)
    ).fetchone()


def create_conversation():

    conversation_id = str(uuid.uuid4())
    timestamp = now()

    with get_db() as db:

        db.execute("""
            INSERT INTO conversations
            (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
        """, (
            conversation_id,
            "New conversation",
            timestamp,
            timestamp
        ))

        db.commit()

    return conversation_id


def save_message(conversation_id, role, content):

    message_id = str(uuid.uuid4())

    with get_db() as db:

        db.execute("""
            INSERT INTO messages
            (id, conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            message_id,
            conversation_id,
            role,
            content,
            now()
        ))

        db.execute("""
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
        """, (
            now(),
            conversation_id
        ))

        db.commit()

    return message_id


# ==========================================
# 3. FILE EXTRACTION
# ==========================================

def extract_file_text(file_path, extension):

    try:

        if extension in ("txt", "csv"):

            return file_path.read_text(
                encoding="utf-8",
                errors="replace"
            )[:30000]

        elif extension == "pdf":

            output = []

            with pymupdf.open(file_path) as pdf:

                for page in pdf:
                    output.append(page.get_text())

            return "\n".join(output)[:30000]

        elif extension == "docx":

            document = Document(file_path)

            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )[:30000]

        elif extension == "xlsx":

            workbook = load_workbook(
                file_path,
                read_only=True,
                data_only=True
            )

            output = []

            try:

                for sheet in workbook.worksheets:

                    output.append("SHEET: " + sheet.title)

                    for row in sheet.iter_rows(values_only=True):

                        output.append(
                            " | ".join(
                                str(value) if value is not None else ""
                                for value in row
                            )
                        )

            finally:
                workbook.close()

            return "\n".join(output)[:30000]

        return ""

    except Exception as error:

        print("File extraction error:", repr(error))
        traceback.print_exc()

        return ""


def save_attachment(message_id, conversation_id, uploaded_file):

    original_name = secure_filename(
        uploaded_file.filename
    )

    if not original_name:
        raise ValueError("Invalid filename.")

    extension = (
        Path(original_name)
        .suffix
        .lower()
        .lstrip(".")
    )

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported file type: " + extension
        )

    file_bytes = uploaded_file.read()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    mime_type = (
        uploaded_file.mimetype
        or "application/octet-stream"
    )

    if extension in IMAGE_EXTENSIONS:

        if not mime_type.startswith("image/"):
            raise ValueError("Invalid image file.")

    stored_name = str(uuid.uuid4()) + "." + extension

    folder = UPLOAD_DIR / conversation_id

    folder.mkdir(parents=True, exist_ok=True)

    file_path = folder / stored_name

    file_path.write_bytes(file_bytes)

    extracted_text = extract_file_text(
        file_path,
        extension
    )

    attachment_id = str(uuid.uuid4())

    with get_db() as db:

        db.execute("""
            INSERT INTO attachments
            (id, message_id, original_name, stored_name,
             mime_type, extracted_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            attachment_id,
            message_id,
            original_name,
            stored_name,
            mime_type,
            extracted_text,
            now()
        ))

        db.commit()

    image_part = None

    if extension in IMAGE_EXTENSIONS:

        image_part = types.Part.from_bytes(
            data=file_bytes,
            mime_type=mime_type
        )

    return {
        "id": attachment_id,
        "name": original_name,
        "mime_type": mime_type
    }, image_part


def get_file_context(conversation_id):

    with get_db() as db:

        rows = db.execute("""
            SELECT a.original_name, a.extracted_text

            FROM attachments a

            JOIN messages m
            ON a.message_id = m.id

            WHERE m.conversation_id = ?

            AND a.extracted_text IS NOT NULL
            AND a.extracted_text != ''

            ORDER BY a.created_at DESC

            LIMIT 8
        """, (conversation_id,)).fetchall()

    sections = []

    for row in reversed(rows):

        sections.append(
            "FILE: " + row["original_name"] +
            "\nCONTENT:\n" +
            row["extracted_text"][:12000]
        )

    return "\n\n".join(sections)


# ==========================================
# 4. WEB SEARCH
# ==========================================

def should_search_web(message):

    message = message.lower().strip()

    patterns = [
        r"\blatest\b",
        r"\bcurrent\b",
        r"\btoday\b",
        r"\bright now\b",
        r"\brecent\b",
        r"\bthis week\b",
        r"\bthis month\b",
        r"\bnews\b",
        r"\bweather\b",
        r"\bstock price\b",
        r"\bsearch (the )?web\b",
        r"\bsearch online\b",
        r"\bsearch for\b",
        r"\blook up\b",
        r"\bfind\b",
        r"\bjob openings?\b",
        r"\bvacancies\b",
        r"\bhiring\b",
        r"\brecruitment\b",
        r"\bapplication link\b",
        r"\bcareer page\b",
        r"\bfounder of\b",
        r"\bprice of\b",
        r"\bavailable now\b"
    ]

    return any(
        re.search(pattern, message)
        for pattern in patterns
    )


def search_web(query):

    results_data = []
    sources = []

    try:

        search_query = query

        if any(word in query.lower() for word in [
            "job", "jobs", "vacancy", "hiring", "opening"
        ]):

            search_query += (
                " official company careers job postings"
            )

        with DDGS() as ddgs:

            results = ddgs.text(
                search_query,
                region="wt-wt",
                safesearch="moderate",
                max_results=8
            )

            for result in results:

                title = result.get("title", "").strip()
                raw_url = result.get("href", "")
                snippet = result.get("body", "").strip()

                if not title or not snippet:
                    continue

                url = urljoin(
                    "https://duckduckgo.com",
                    raw_url
                )

                parsed = urlparse(url)

                if parsed.netloc.endswith("duckduckgo.com"):

                    destination = parse_qs(
                        parsed.query
                    ).get("uddg", [])

                    if destination:

                        url = unquote(destination[0])
                        parsed = urlparse(url)

                if parsed.scheme not in ("http", "https"):
                    url = None

                if parsed.netloc.endswith("duckduckgo.com"):
                    url = None

                results_data.append({
                    "title": title,
                    "url": url,
                    "snippet": snippet
                })

                if url:

                    sources.append({
                        "title": title,
                        "url": url
                    })

    except Exception as error:

        print("Web search error:", repr(error))
        traceback.print_exc()

    unique_sources = []
    seen = set()

    for source in sources:

        if source["url"] not in seen:

            seen.add(source["url"])
            unique_sources.append(source)

    return results_data, unique_sources


# ==========================================
# 5. CONVERSATION HISTORY
# ==========================================

def prepare_history(conversation_id, current_message_id):

    with get_db() as db:

        rows = db.execute("""
            SELECT role, content

            FROM messages

            WHERE conversation_id = ?
            AND id != ?

            ORDER BY created_at DESC

            LIMIT 12
        """, (
            conversation_id,
            current_message_id
        )).fetchall()

    contents = []

    for row in reversed(rows):

        if row["role"] not in ("user", "assistant"):
            continue

        role = (
            "model"
            if row["role"] == "assistant"
            else "user"
        )

        contents.append(
            types.Content(
                role=role,
                parts=[
                    types.Part.from_text(
                        text=row["content"][:5000]
                    )
                ]
            )
        )

    return contents


# ==========================================
# 6. HOME AND HEALTH
# ==========================================

@app.route("/")
def home():
    return send_file(BASE_DIR / "index.html")


@app.route("/health")
def health():
    try:
        with get_db() as db:
            db.execute("SELECT 1")

        return jsonify({
            "status": "healthy",
            "application": "KITO.AI",
            "database": "connected"
        })

    except Exception as error:
        print("Health check error:", repr(error))

        return jsonify({
            "status": "unhealthy",
            "database": "error"
        }), 500


# ==========================================
# GEMINI DIAGNOSTIC TEST
# ==========================================

@app.route("/test-gemini")
def test_gemini():
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents="Reply with exactly: KITO AI is working!"
        )

        return jsonify({
            "status": "success",
            "model": MODEL_NAME,
            "reply": response.text
        })

    except Exception as error:
        print("GEMINI TEST ERROR:", repr(error))
        traceback.print_exc()

        return jsonify({
            "status": "failed",
            "error": repr(error)
        }), 500

# ==========================================
# 7. CONVERSATIONS
# ==========================================

@app.route("/conversations", methods=["GET"])
def list_conversations():

    with get_db() as db:

        rows = db.execute("""
            SELECT id, title, created_at, updated_at

            FROM conversations

            ORDER BY updated_at DESC
        """).fetchall()

    return jsonify({
        "conversations": [
            dict(row) for row in rows
        ]
    })


@app.route("/conversations", methods=["POST"])
def new_conversation():

    conversation_id = create_conversation()

    return jsonify({
        "id": conversation_id,
        "title": "New conversation"
    })


# ==========================================
# 8. GET CONVERSATION
# ==========================================

@app.route("/conversations/<conversation_id>", methods=["GET"])
def get_conversation(conversation_id):

    with get_db() as db:

        if not conversation_exists(db, conversation_id):

            return jsonify({
                "error": "Conversation not found."
            }), 404

        messages = db.execute("""
            SELECT id, role, content, created_at

            FROM messages

            WHERE conversation_id = ?

            ORDER BY created_at ASC
        """, (conversation_id,)).fetchall()

        output = []

        for message in messages:

            attachments = db.execute("""
                SELECT id, original_name, mime_type

                FROM attachments

                WHERE message_id = ?
            """, (message["id"],)).fetchall()

            output.append({
                "id": message["id"],
                "role": message["role"],
                "content": message["content"],
                "created_at": message["created_at"],
                "attachments": [
                    dict(item) for item in attachments
                ]
            })

    return jsonify({
        "id": conversation_id,
        "messages": output
    })


# ==========================================
# 9. RENAME CONVERSATION
# ==========================================

@app.route("/conversations/<conversation_id>", methods=["PATCH"])
def rename_conversation(conversation_id):

    data = request.get_json(silent=True) or {}

    title = str(
        data.get("title", "")
    ).strip()[:80]

    if not title:

        return jsonify({
            "error": "Enter a conversation name."
        }), 400

    with get_db() as db:

        if not conversation_exists(db, conversation_id):

            return jsonify({
                "error": "Conversation not found."
            }), 404

        db.execute("""
            UPDATE conversations

            SET title = ?, updated_at = ?

            WHERE id = ?
        """, (
            title,
            now(),
            conversation_id
        ))

        db.commit()

    return jsonify({
        "success": True
    })


# ==========================================
# 10. DELETE CONVERSATION
# ==========================================

@app.route("/conversations/<conversation_id>", methods=["DELETE"])
def delete_conversation(conversation_id):

    with get_db() as db:

        if not conversation_exists(db, conversation_id):

            return jsonify({
                "error": "Conversation not found."
            }), 404

        db.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,)
        )

        db.commit()

    folder = UPLOAD_DIR / conversation_id

    if folder.exists():

        shutil.rmtree(
            folder,
            ignore_errors=True
        )

    return jsonify({
        "success": True
    })


# ==========================================
# 11. CHAT REQUEST DATA
# ==========================================

def get_chat_request_data():

    if request.is_json:

        data = request.get_json(silent=True) or {}

        message = str(
            data.get("message", "")
        ).strip()

        conversation_id = str(
            data.get("conversation_id")
            or data.get("conversationId")
            or ""
        ).strip()

        uploaded_files = []

    else:

        message = request.form.get(
            "message", ""
        ).strip()

        conversation_id = (
            request.form.get("conversation_id")
            or request.form.get("conversationId")
            or ""
        ).strip()

        uploaded_files = request.files.getlist("files")

    return message, conversation_id, uploaded_files


# ==========================================
# 12. CHAT API
# ==========================================

@app.route("/chat", methods=["POST"])
def chat():

    try:

        print("KITO chat request received.")

        message, conversation_id, uploaded_files = (
            get_chat_request_data()
        )

        if not message and not uploaded_files:

            return jsonify({
                "error": "Enter a message or attach a file."
            }), 400

        if len(message) > 10000:

            return jsonify({
                "error": "Message is too long."
            }), 400

        if len(uploaded_files) > 5:

            return jsonify({
                "error": "Maximum 5 files per message."
            }), 400

        if request.content_length and request.content_length > 20 * 1024 * 1024:

            return jsonify({
                "error": "Total request size exceeds 20 MB."
            }), 413

        if not conversation_id:

            conversation_id = create_conversation()

        with get_db() as db:

            if not conversation_exists(db, conversation_id):

                return jsonify({
                    "error": "Conversation not found."
                }), 404

        display_message = (
            message
            or "Please analyse the attached file(s)."
        )

        user_message_id = save_message(
            conversation_id,
            "user",
            display_message
        )

        attachment_results = []
        image_parts = []

        for uploaded_file in uploaded_files:

            if not uploaded_file.filename:
                continue

            result, image_part = save_attachment(
                user_message_id,
                conversation_id,
                uploaded_file
            )

            attachment_results.append(result)

            if image_part:
                image_parts.append(image_part)

        # Previous conversation messages
        contents = prepare_history(
            conversation_id,
            user_message_id
        )

        # Uploaded file text
        file_context = get_file_context(
            conversation_id
        )

        # Web search
        sources = []
        search_context = ""

        if message and should_search_web(message):

            search_results, sources = search_web(message)

            search_context = "\n\n".join([
                f"TITLE: {item['title']}\n"
                f"URL: {item['url'] or 'Unavailable'}\n"
                f"SNIPPET: {item['snippet']}"
                for item in search_results
            ])

        prompt_sections = [
            "USER QUESTION:\n" + display_message
        ]

        if file_context:

            prompt_sections.append(
                "UPLOADED FILE CONTENT:\n" + file_context
            )

        if search_context:

            prompt_sections.append(
                "WEB SEARCH RESULTS:\n" + search_context
            )

        if (
            message
            and should_search_web(message)
            and not search_context
        ):

            prompt_sections.append(
                "Web search did not return usable results. "
                "Do not invent current information."
            )

        user_prompt = "\n\n".join(prompt_sections)

        parts = [
            types.Part.from_text(
                text=user_prompt
            )
        ]

        parts.extend(image_parts)

        contents.append(
            types.Content(
                role="user",
                parts=parts
            )
        )

        print("Sending request to Gemini...")
        print("Gemini model:", MODEL_NAME)

        # Gemini API request
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.3,
                max_output_tokens=1800
            )
        )

        answer = response.text

        if not answer:

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        # Save assistant response
        save_message(
            conversation_id,
            "assistant",
            answer
        )

        with get_db() as db:

            count = db.execute("""
                SELECT COUNT(*) AS total

                FROM messages

                WHERE conversation_id = ?
                AND role = 'assistant'
            """, (conversation_id,)).fetchone()["total"]

            if count == 1:

                title = display_message[:55]

                db.execute("""
                    UPDATE conversations

                    SET title = ?, updated_at = ?

                    WHERE id = ?
                """, (
                    title,
                    now(),
                    conversation_id
                ))

                db.commit()

        print("Gemini response generated successfully.")

        return jsonify({
            "reply": answer,
            "sources": sources,
            "conversation_id": conversation_id,
            "attachments": attachment_results
        })

    except ValueError as error:

        print("KITO validation error:", repr(error))

        return jsonify({
            "error": str(error)
        }), 400

    except Exception as error:

        print("\n========== KITO CHAT ERROR ==========")

        print("Error:", repr(error))

        traceback.print_exc()

        print("====================================\n")

        return jsonify({
            "error": "Something went wrong. Please try again."
        }), 500


# ==========================================
# 13. FILE SIZE ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Uploaded request is too large. Maximum size is 20 MB."
    }), 413


# ==========================================
# 14. START APPLICATION
# ==========================================

init_db()

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
