import os
import sys
import time

import paths


def start_cortex():
    print("Type in 'Wake Up' to start the model or 'exit' to quit")
    while True:
        try:
            user_log = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nTERMINATING...")
            break

        if not user_log:
            continue
        if user_log == "exit":
            print("TERMINATING...")
            time.sleep(1)
            break
        if "wake up" in user_log:
            os.startfile(str(paths.ROOT / "cortex.py"))
        else:
            print("INVALID INPUT! PLEASE TRY AGAIN....")


if __name__ == "__main__":
    start_cortex()
