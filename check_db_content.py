import sqlite3
import os

DATABASE = 'users.db'

print(f"Checking database: {DATABASE}")
if not os.path.exists(DATABASE):
    print("Database file does not exist!")
else:
    try:
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        
        # Check users
        print("\n--- Users ---")
        c.execute("SELECT id, username FROM users")
        users = c.fetchall()
        for u in users:
            print(u)
            
        # Check reports
        print("\n--- Reports ---")
        c.execute("SELECT * FROM reports")
        reports = c.fetchall()
        print(f"Total Reports: {len(reports)}")
        for r in reports:
            print(r)
            
        conn.close()
    except Exception as e:
        print(f"Error reading database: {e}")
