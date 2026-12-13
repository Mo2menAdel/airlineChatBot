"""Run the Northstar Air demo site and its SQLite-backed API with ``python main.py``."""

import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import date, timedelta
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4


HOST = "127.0.0.1"
PORT = 8000
WEB_ROOT = Path(__file__).resolve().parent
DB_PATH = WEB_ROOT / "airline.db"
CHAT_SESSIONS = {}
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

CHAT_TOOLS = [
    {"type": "function", "name": "search_flights", "description": "Search available flights for an exact travel date and destination. Use ISO date format YYYY-MM-DD. Ask the user for missing destination or date first.", "parameters": {"type": "object", "properties": {"destination": {"type": "string"}, "date": {"type": "string"}, "origin": {"type": "string", "description": "Origin city or airport code, or empty string when unspecified"}}, "required": ["destination", "date", "origin"]}},
    {"type": "function", "name": "prepare_booking", "description": "Prepare a booking after the user chooses a flight. It does not create a booking; it presents details and asks for explicit confirmation. Ask for passenger name and email if not known.", "parameters": {"type": "object", "properties": {"flight_id": {"type": "string"}, "passenger_name": {"type": "string"}, "passenger_email": {"type": "string"}}, "required": ["flight_id", "passenger_name", "passenger_email"]}},
    {"type": "function", "name": "confirm_booking", "description": "Create the pending booking only after the user explicitly replies yes or confirms the booking details shown by the assistant.", "parameters": {"type": "object", "properties": {}, "required": []}},
]

CHAT_INSTRUCTIONS = """You are Northstar Air's friendly flight booking assistant. Have a natural, concise conversation. Only provide flight availability from search_flights results; never invent flights or prices. Ask for destination and exact date if missing. For a booking, ensure the user has chosen a result, collect the passenger's full name and email, then call prepare_booking. That tool only prepares a booking: clearly show its flight number, route, date, time, and fare, and ask the user to explicitly confirm. Call confirm_booking only when the latest user message explicitly confirms (such as 'yes', 'confirm', or 'book it') and a prepared booking exists. Never claim a booking is complete until confirm_booking succeeds. For unrelated small talk, respond naturally and offer flight help. Do not say that payment was processed; bookings are demo reservations."""


def call_gemini(input_value, session_id, passenger_name):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("The chat assistant needs GEMINI_API_KEY. Create a free API key in Google AI Studio, set it in the environment, and restart the app.")
    session = CHAT_SESSIONS.setdefault(session_id, {})
    context = f"\nToday's date is {date.today().isoformat()}. The passenger's current display name is {passenger_name or 'unknown'}."
    if session.get("search_results"):
        context += " Previously shown flight results (use IDs only to identify the passenger's explicit choice): " + json.dumps(session["search_results"])
    body = {"model": GEMINI_MODEL, "system_instruction": CHAT_INSTRUCTIONS + context,
            "input": input_value, "tools": CHAT_TOOLS}
    if session.get("interaction_id"):
        body["previous_interaction_id"] = session["interaction_id"]
    payload = json.dumps(body).encode()
    request = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/interactions", data=payload,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"Google Gemini API error ({exc.code}): {detail[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Google Gemini: {exc.reason}") from exc


def search_flights(destination, travel_date, origin=""):
    try:
        date.fromisoformat(travel_date)
    except ValueError:
        return {"error": "Please provide the travel date as a specific calendar day."}
    with connect_db() as db:
        rows = db.execute("""SELECT * FROM flights WHERE travel_date=? AND booked<capacity
            AND (lower(destination) LIKE ? OR lower(destination_code)=?)
            AND (?='' OR lower(origin) LIKE ? OR lower(origin_code)=?)
            ORDER BY depart""", (travel_date, f"%{destination.lower()}%", destination.lower(),
                origin.lower(), f"%{origin.lower()}%", origin.lower())).fetchall()
    return {"flights": [{"id": r["id"], "number": r["number"], "from": r["origin"],
        "fromCode": r["origin_code"], "to": r["destination"], "toCode": r["destination_code"],
        "date": r["travel_date"], "depart": r["depart"], "arrive": r["arrive"],
        "seatsAvailable": r["capacity"]-r["booked"], "price": r["price"]} for r in rows]}


def prepare_booking(session_id, flight_id, name, email):
    if not name.strip() or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email.strip()):
        return {"error": "A passenger name and valid email address are required."}
    with connect_db() as db:
        row = db.execute("SELECT * FROM flights WHERE id=? AND booked<capacity", (flight_id,)).fetchone()
    if not row:
        return {"error": "That flight is no longer available. Search again for current options."}
    flight = {"id": row["id"], "number": row["number"], "from": row["origin"], "to": row["destination"],
        "date": row["travel_date"], "depart": row["depart"], "arrive": row["arrive"], "price": row["price"]}
    CHAT_SESSIONS.setdefault(session_id, {})["pending"] = {"flight": flight, "name": name.strip(), "email": email.strip()}
    return {"prepared": True, "flight": flight, "passenger": name.strip(), "email": email.strip(),
            "message": "Booking is not confirmed yet. Ask the passenger to confirm these details."}


def confirm_booking(session_id, latest_user_text):
    session = CHAT_SESSIONS.get(session_id, {})
    pending = session.get("pending")
    if not pending:
        return {"error": "There is no prepared booking to confirm. Ask the passenger to choose a flight first."}
    if not re.fullmatch(r"\s*(yes( please)?|confirm(ed)?|book it|book this flight|go ahead|i confirm|please book it)[!. ]*\s*", latest_user_text, re.I):
        return {"error": "The latest message is not an explicit confirmation. Ask the passenger to reply yes or confirm."}
    flight = pending["flight"]
    booking_id = "b" + uuid4().hex[:12]
    try:
        with connect_db() as db:
            db.execute("INSERT INTO passengers(name,email) VALUES (?,?) ON CONFLICT(email) DO UPDATE SET name=excluded.name",
                       (pending["name"], pending["email"]))
            updated = db.execute("UPDATE flights SET booked=booked+1 WHERE id=? AND booked<capacity", (flight["id"],))
            if updated.rowcount != 1:
                return {"error": "That flight just sold out. Search again for current availability."}
            db.execute("""INSERT INTO bookings(id,flight_id,passenger_id,created,paid)
                VALUES (?,?,(SELECT id FROM passengers WHERE email=?),?,0)""",
                (booking_id, flight["id"], pending["email"], int(__import__("time").time()*1000)))
    except sqlite3.Error as exc:
        return {"error": f"Could not save the booking: {exc}"}
    session.pop("pending", None)
    return {"confirmed": True, "bookingId": booking_id, "flight": flight, "passenger": pending["name"]}


@contextmanager
def connect_db():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize_db():
    with connect_db() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS flights (
                id TEXT PRIMARY KEY, number TEXT NOT NULL UNIQUE,
                origin TEXT NOT NULL, origin_code TEXT NOT NULL,
                destination TEXT NOT NULL, destination_code TEXT NOT NULL,
                travel_date TEXT NOT NULL, depart TEXT NOT NULL, arrive TEXT NOT NULL,
                capacity INTEGER NOT NULL CHECK(capacity > 0), booked INTEGER NOT NULL DEFAULT 0,
                price REAL NOT NULL DEFAULT 249
            );
            CREATE TABLE IF NOT EXISTS passengers (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY, value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS bookings (
                id TEXT PRIMARY KEY, flight_id TEXT NOT NULL REFERENCES flights(id),
                passenger_id INTEGER NOT NULL REFERENCES passengers(id),
                created INTEGER NOT NULL, paid INTEGER NOT NULL DEFAULT 0
            );
        """)
        if db.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 0:
            today = date.today()
            seed = [
                ("f1", "NS 204", "Cairo", "CAI", "London", "LHR", 1, "08:20", "12:10", 48, 31),
                ("f2", "NS 318", "Cairo", "CAI", "Dubai", "DXB", 1, "11:45", "17:05", 52, 49),
                ("f3", "NS 127", "Alexandria", "HBE", "Rome", "FCO", 2, "14:10", "17:35", 40, 18),
                ("f4", "NS 452", "Cairo", "CAI", "Istanbul", "IST", 2, "19:30", "22:00", 56, 56),
                ("f5", "NS 609", "Luxor", "LXR", "Paris", "CDG", 3, "06:55", "12:20", 44, 12),
            ]
            db.executemany("""INSERT INTO flights
                (id,number,origin,origin_code,destination,destination_code,travel_date,depart,arrive,capacity,booked)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""", [
                (i, n, origin, oc, dest, dc, (today + timedelta(days=offset)).isoformat(), dep, arr, cap, booked)
                for i,n,origin,oc,dest,dc,offset,dep,arr,cap,booked in seed
            ])
            db.execute("INSERT INTO passengers(name,email) VALUES (?,?)", ("Alex Morgan", "alex@example.com"))
            db.execute("INSERT INTO passengers(name,email) VALUES (?,?)", ("Jamie Lee", "jamie@example.com"))
            db.execute("""INSERT INTO bookings(id,flight_id,passenger_id,created) VALUES
                ('b1','f1',(SELECT id FROM passengers WHERE email='alex@example.com'),strftime('%s','now')*1000),
                ('b2','f3',(SELECT id FROM passengers WHERE email='jamie@example.com'),strftime('%s','now')*1000)""")


def read_state():
    with connect_db() as db:
        flights = [dict(id=r["id"], number=r["number"], **{
            "from": r["origin"], "fromCode": r["origin_code"], "to": r["destination"],
            "toCode": r["destination_code"], "date": r["travel_date"], "depart": r["depart"],
            "arrive": r["arrive"], "capacity": r["capacity"], "booked": r["booked"], "price": r["price"]
        }) for r in db.execute("SELECT * FROM flights ORDER BY travel_date,depart")]
        bookings = [dict(id=r["id"], flightId=r["flight_id"], passenger=r["name"],
                         email=r["email"], created=r["created"], paid=bool(r["paid"]))
                    for r in db.execute("""SELECT b.*,p.name,p.email FROM bookings b
                        JOIN passengers p ON p.id=b.passenger_id ORDER BY b.created DESC""")]
        passengers = [dict(name=r["name"], email=r["email"]) for r in db.execute("SELECT name,email FROM passengers")]
        passenger_name = db.execute("SELECT value FROM app_settings WHERE key='passenger_name'").fetchone()
        return {"flights": flights, "bookings": bookings, "passengers": passengers,
                "passengerName": passenger_name[0] if passenger_name else "Alex Morgan"}


class AirlineHandler(SimpleHTTPRequestHandler):
    def send_json(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/state":
            return self.send_json(200, read_state())
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/chat":
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                messages = payload.get("messages", [])
                session_id = str(payload.get("sessionId", ""))
                if not session_id or not isinstance(messages, list) or not messages:
                    return self.send_json(400, {"error": "A chat session and message are required."})
                safe_messages = [{"role": m["role"], "content": str(m["content"])}
                    for m in messages[-16:] if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
                if not safe_messages or safe_messages[-1]["role"] != "user":
                    return self.send_json(400, {"error": "The latest chat message must be from the user."})
                latest_user_text = safe_messages[-1]["content"]
                passenger_name = str(payload.get("passengerName", ""))
                input_value = latest_user_text
                tool_results = []
                processed_calls = set()
                for _ in range(5):
                    response = call_gemini(input_value, session_id, passenger_name)
                    CHAT_SESSIONS.setdefault(session_id, {})["interaction_id"] = response["id"]
                    calls = [step for step in response.get("steps", [])
                             if step.get("type") == "function_call" and step.get("id") not in processed_calls]
                    if not calls:
                        answer = response.get("output_text") or "\n".join(
                            part.get("text", "") for step in response.get("steps", [])
                            if step.get("type") == "model_output"
                            for part in step.get("content", []) if part.get("type") == "text")
                        answer = answer or "I'm sorry, I couldn't form a reply. Please try again."
                        result = {"reply": answer}
                        if any(item.get("confirmed") for item in tool_results):
                            result["state"] = read_state()
                        return self.send_json(200, result)
                    function_results = []
                    for call in calls:
                        processed_calls.add(call.get("id"))
                        try:
                            args = call.get("arguments", {})
                            if isinstance(args, str):
                                args = json.loads(args)
                            if call["name"] == "search_flights":
                                output = search_flights(args["destination"], args["date"], args["origin"])
                                if "flights" in output:
                                    CHAT_SESSIONS.setdefault(session_id, {})["search_results"] = output["flights"]
                            elif call["name"] == "prepare_booking":
                                output = prepare_booking(session_id, args["flight_id"], args["passenger_name"], args["passenger_email"])
                            elif call["name"] == "confirm_booking":
                                output = confirm_booking(session_id, latest_user_text)
                                if output.get("confirmed"):
                                    tool_results.append(output)
                            else:
                                output = {"error": "Unknown assistant action."}
                        except (KeyError, TypeError, ValueError) as exc:
                            output = {"error": f"Invalid assistant action: {exc}"}
                        function_results.append({"type": "function_result", "name": call["name"],
                            "call_id": call["id"], "result": [{"type": "text", "text": json.dumps(output)}]})
                    input_value = function_results
                return self.send_json(502, {"error": "The assistant reached its tool-call limit. Please try again."})
            except (RuntimeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                return self.send_json(502, {"error": str(exc)})
        if self.path != "/api/state":
            return self.send_json(404, {"error": "Not found"})
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            flights, bookings = payload["flights"], payload["bookings"]
            with connect_db() as db:
                # Save the current browser state in one transaction. Passenger records are
                # keyed by email and booking rows reference both passenger and flight.
                for f in flights:
                    db.execute("""INSERT INTO flights
                      (id,number,origin,origin_code,destination,destination_code,travel_date,depart,arrive,capacity,booked,price)
                      VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                      number=excluded.number,origin=excluded.origin,origin_code=excluded.origin_code,
                      destination=excluded.destination,destination_code=excluded.destination_code,
                      travel_date=excluded.travel_date,depart=excluded.depart,arrive=excluded.arrive,
                      capacity=excluded.capacity,booked=excluded.booked,price=excluded.price""",
                      (f["id"],f["number"],f["from"],f["fromCode"],f["to"],f["toCode"],f["date"],
                       f["depart"],f["arrive"],int(f["capacity"]),int(f["booked"]),float(f.get("price",249))))
                for b in bookings:
                    db.execute("INSERT INTO passengers(name,email) VALUES (?,?) ON CONFLICT(email) DO UPDATE SET name=excluded.name",
                               (b["passenger"],b["email"]))
                db.execute("DELETE FROM bookings")
                for b in bookings:
                    db.execute("""INSERT INTO bookings(id,flight_id,passenger_id,created,paid)
                      VALUES (?,?,(SELECT id FROM passengers WHERE email=?),?,?)""",
                      (b["id"],b["flightId"],b["email"],int(b.get("created",0)),int(bool(b.get("paid",False)))))
                if payload.get("passengerName"):
                    db.execute("INSERT INTO app_settings(key,value) VALUES ('passenger_name',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                               (payload["passengerName"],))
            return self.send_json(200, {"ok": True})
        except (KeyError, TypeError, ValueError, sqlite3.Error, json.JSONDecodeError) as exc:
            return self.send_json(400, {"error": str(exc)})


def main():
    initialize_db()
    handler = partial(AirlineHandler, directory=str(WEB_ROOT))
    server = ThreadingHTTPServer((HOST, PORT), handler)
    print(f"Northstar Air is running at http://{HOST}:{PORT}")
    print(f"SQLite database: {DB_PATH}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Northstar Air.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
