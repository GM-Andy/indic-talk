# Frame-step sync labelling (about 3 hours for 200 clips)

You see short face clips with sound. For each clip in label_sheet.csv:
1. Open the clip in a player that steps one frame at a time (VLC: press E; mpv: the . and , keys). The clips run at 25 frames per second.
2. Find a clear lip closure, a p, b or m sound (lips pressed together). Write the frame number where the lips first touch in closure1_frame.
3. Play the same moment with sound and find the frame where you hear the burst or hum of that sound. Use the player's audio waveform, or Audacity on the wav, to find it. Write it in sound1_frame.
4. offset_frames = closure1_frame minus sound1_frame (positive: lips close after the sound). Repeat with a second closure if you can and write the average.
5. confidence_1to3: 1 = could not tell, 3 = sure. Skip clips with no visible closure (write nothing, add a note).
Rules: do not look at any model scores or the label key. Do not label the same clip twice in a row; take breaks. Label in order.
