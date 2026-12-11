# 3-minute demo script

**0:00-0:25  The problem.** "Dictation and voice assistants fail people with dysarthria, the people who need them most. SpeakEasy trains speech tools to understand them." (Show the home page.)

**0:25-1:05  Collecting data, no server.** Open the Training tab. Show the instructions, tap the microphone, read one phrase, tap stop. Show 3 takes of a prompt, then tap **Export data** and open the zip: WAV files, metadata.csv, manifest.jsonl. "Anyone can contribute from a browser, for free, and get training-ready data."

**1:05-2:05  Personalization (Colab).** Show the Colab link page, "Personalize your model". Calibration: say a phrase, show the score ("WER 62%, Hard for the model"). Next: the model learns from the recording, "say it again", the score drops. Mention held-out phrases and that a bad update is undone.

**2:05-2:35  The model.** One slide: Whisper-small.en + LoRA, TORGO + UA-Speech + our recordings, 45% WER on unseen speakers. Be honest that it is not perfect.

**2:35-3:00  Impact and next steps.** Who it helps; free to collect, free to run in Colab; next: more speakers, a downloadable model, permanent hosting. How IBM Bob helped (say what is true).

Tips: keep the page zoomed in, record in a quiet room, rehearse once, and have a pre-recorded fallback for the Colab part.
