import sqlite3

# Connect and force table generation if missing
conn = sqlite3.connect("database.db")
cursor = conn.cursor()

print("Initializing database tables...")
cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        role TEXT NOT NULL,
        identifier TEXT UNIQUE NOT NULL,
        batch TEXT NOT NULL,
        password TEXT NOT NULL
    )
''')

cursor.execute('''
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        timestamp TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id)
    )
''')
conn.commit()

try:
    cursor.execute('''
        INSERT INTO users (name, role, identifier, batch, password)
        VALUES ('Admin Teacher', 'Teacher', 'ADMIN01', 'Staff-2026', 'admin123')
    ''')
    conn.commit()
    print("🎉 Success! Admin Teacher profile created (ID: ADMIN01, Pass: admin123)")
except sqlite3.IntegrityError:
    print("ℹ️ Admin profile already exists in database file.")
finally:
    conn.close()