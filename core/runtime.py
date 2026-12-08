"""Long-running background features (vision pipelines) and their state."""

import threading

virtual_mouse_thread = None
object_tracker_thread = None
virtual_mouse_stop = threading.Event()
object_tracker_stop = threading.Event()


def start_virtual_mouse():
    global virtual_mouse_thread
    if virtual_mouse_thread and virtual_mouse_thread.is_alive():
        return "Virtual mouse is already running."
    from vision import virtual_mouse
    virtual_mouse_stop.clear()
    virtual_mouse_thread = threading.Thread(
        target=virtual_mouse.v_mouse, kwargs={"stop_event": virtual_mouse_stop},
        daemon=True,
    )
    virtual_mouse_thread.start()
    return "Virtual mouse started. Say 'close virtual mouse' to stop it."


def stop_virtual_mouse():
    if virtual_mouse_thread and virtual_mouse_thread.is_alive():
        virtual_mouse_stop.set()
        return "Stopping virtual mouse..."
    return "Virtual mouse is not currently running."


def start_object_tracker():
    global object_tracker_thread
    if object_tracker_thread and object_tracker_thread.is_alive():
        return "Object tracker is already running."
    from vision import object_tracking
    object_tracker_stop.clear()
    object_tracker_thread = threading.Thread(
        target=object_tracking.object_tracking,
        kwargs={"stop_event": object_tracker_stop},
        daemon=True,
    )
    object_tracker_thread.start()
    return "Object tracker started. Say 'close object tracker' to stop it."


def stop_object_tracker():
    if object_tracker_thread and object_tracker_thread.is_alive():
        object_tracker_stop.set()
        return "Stopping object tracker..."
    return "Object tracker is not currently running."
