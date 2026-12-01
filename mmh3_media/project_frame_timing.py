"""Presentation timestamps for comparing archived takes without decoding pixels."""
def video_frame_timing(path):
    import av

    with av.open(str(path)) as source:
        if not source.streams.video:
            raise ValueError("Saved file has no video stream")
        stream = source.streams.video[0]
        timestamps = {}
        for packet in source.demux(stream):
            if not packet.size:
                continue
            if packet.pts is None:
                raise ValueError("Saved video has no presentation timestamps")
            timestamps[packet.pts] = packet.duration or 0
        if not timestamps:
            raise ValueError("Saved video has no frames")
        ordered = sorted(timestamps)
        base = stream.time_base
        first = ordered[0]
        frames = [float((pts - first) * base) for pts in ordered]
        # HTML media times are relative to the start of the container. Audio
        # priming and edit lists can give the video track a different origin.
        origin = max(0.0, float(first * base) - float(source.start_time or 0) / av.time_base)
        rate = float(stream.average_rate or 0)
        last_duration = float(timestamps[ordered[-1]] * base)
        if last_duration <= 0 and stream.duration is not None:
            last_duration = float(((stream.start_time or 0) + stream.duration - ordered[-1]) * base)
        if last_duration <= 0:
            last_duration = frames[-1] - frames[-2] if len(frames) > 1 else (1 / rate if rate else 0)
        if last_duration <= 0:
            raise ValueError("Cannot determine the duration of the last frame")
        return {"frames": frames, "origin": origin, "duration": frames[-1] + last_duration,
                "fps": rate or None, "has_audio": bool(source.streams.audio)}
