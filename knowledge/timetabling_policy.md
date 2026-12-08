# CSDM Timetabling Policy (working rules used by the system)

## Teaching week
Teaching runs Monday to Friday, 09:00-17:00, in whole-hour slots. 1h, 2h and 3h sessions follow the published
slot table in the dataset; a 4h session (CM4017 Lab) may start at any hour that lets it finish by 17:00.

## Hard constraints (never violated)
- Every session in the dataset is scheduled exactly once per week.
- A room hosts at most one session at a time.
- A member of staff teaches at most one session at a time; every listed staff member attends the session
  (multi-staff labs need all tutors present).
- A student group attends at most one session at a time. Sessions shared by several groups block all of them.
- Seating capacity of the room (or combined rooms) must cover the cohort size.
- Declared unavailability of staff, rooms and groups is respected.

## Oversize cohorts
CM2003 Lecture has 167 students; the largest room (N533) seats 116. The system books N533 together with a second
room (N528) as a relay/overflow room and flags it for the Timetabling Office.

## Soft constraints (weighted preferences)
- Student compactness: avoid idle hours between classes on the same day.
- Lunch: avoid teaching across 12:00-13:00.
- Wednesday afternoon is kept free for sport and enrichment where possible.
- Workload: staff above 4 contact hours/day and student groups above 6 hours/day are penalised.
- Teaching continuity: a module's lecture should not fall later in the week than its labs/tutorials.
- Spread: avoid placing two sessions of the same module on the same day.
- Room fit: avoid large empty rooms (wasted seats).
- Staff preferences ("avoid" slots in data/preferences.json).

## Room suitability
The dataset gives no room types, so all seven rooms (N424 24, N523 24, N525 30, N527 30, N528 60, N530 50,
N533 116 seats) are treated as suitable for lectures, labs and tutorials.

## Change management
Manual edits are validated against all hard constraints before they can be committed, and every commit creates a
new timetable version with an audit record.
