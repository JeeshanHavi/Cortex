"""Alarms and timers — fire in background threads so Cortex stays
responsive while waiting.

Both ask for an optional ringtone path; leaving it empty falls back to
a system beep, so 'set alarm for 7' no longer demands a .wav file.
"""

import datetime
import threading
import time

import winsound  # Windows-only; use pygame or os for cross-platform sound


def play_ringtone(ringtone_path):
    # Play the ringtone sound (works on Windows with .wav files)
    try:
        winsound.PlaySound(ringtone_path, winsound.SND_FILENAME)
    except Exception as e:
        print(f"Error playing the ringtone: {e}")


def _beep(times=3):
    """Fallback alarm: system beeps when no custom ringtone is set."""
    for _ in range(times):
        try:
            winsound.Beep(1400, 400)
            winsound.Beep(900, 400)
        except Exception:
            try:
                winsound.MessageBeep()
            except Exception:
                pass
            time.sleep(0.8)


def _ring(ringtone_path):
    if ringtone_path:
        for _ in range(3):
            play_ringtone(ringtone_path)
    else:
        _beep()


def _wait_for_alarm(alarm_time, ringtone_path):
    while datetime.datetime.now() < alarm_time:
        time.sleep(5)
    print("Alarm ringing!")
    _ring(ringtone_path)


def _wait_for_timer(minutes, ringtone_path):
    time.sleep(minutes * 60)
    print("Timer finished!")
    _ring(ringtone_path)


def set_alarm(ask=input):
    alarm_time_str = ask("Set alarm time (hh:mm): ").strip()
    ringtone_path = ask("Ringtone path (Enter for beep): ").strip()

    try:
        alarm_time = datetime.datetime.strptime(alarm_time_str, "%H:%M")
    except ValueError:
        print("Invalid time format. Please use 'hh:mm' format.")
        return

    now = datetime.datetime.now()
    alarm_time = alarm_time.replace(year=now.year, month=now.month, day=now.day)
    if alarm_time <= now:
        # Alarm time is in the past, set it for the next day
        alarm_time += datetime.timedelta(days=1)

    print(f"Alarm set for {alarm_time.strftime('%H:%M')}.")
    threading.Thread(target=_wait_for_alarm,
                     args=(alarm_time, ringtone_path), daemon=True).start()


def set_timer(ask=input):
    duration_input = ask("Set timer duration (in minutes): ").strip()
    ringtone_path = ask("Ringtone path (Enter for beep): ").strip()

    try:
        duration_minutes = int(duration_input)
    except ValueError:
        print("Invalid input. Please enter a number for minutes.")
        return

    if duration_minutes <= 0:
        print("Please enter a positive number of minutes.")
        return

    print(f"Timer set for {duration_minutes} minute(s).")
    threading.Thread(target=_wait_for_timer,
                     args=(duration_minutes, ringtone_path),
                     daemon=True).start()


def main(ask=input):
    choice = ask("alarm or timer? ").strip().lower()

    if choice == "alarm":
        set_alarm(ask=ask)
    elif choice == "timer":
        set_timer(ask=ask)
    else:
        print("Invalid choice. Please enter 'alarm' or 'timer'.")


if __name__ == "__main__":
    main()
