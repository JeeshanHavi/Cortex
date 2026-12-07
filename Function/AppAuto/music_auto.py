import webbrowser


def _get_search():
    """Import the YouTube search class lazily.

    Prefers pytubefix (maintained fork of the unmaintained pytube).
    """
    try:
        from pytubefix import Search
    except ImportError:
        from pytube import Search
    return Search


def play_music(user):
    music_query = user.strip()
    if not music_query:
        print("No music query provided.")
        return

    try:
        Search = _get_search()
    except ImportError:
        msg = "Music playback requires 'pytubefix' (or 'pytube'): pip install pytubefix"
        print(msg)
        return msg

    try:
        search = Search(music_query)
        if search.results:
            video = search.results[0]
            print(f"Playing: {video.title}")
            webbrowser.open(video.watch_url)
            return f"Playing: {video.title}"
        msg = "No results found for your query."
        print(msg)
        return msg
    except Exception as e:
        msg = f"Error searching for music: {e}"
        print(msg)
        return msg
