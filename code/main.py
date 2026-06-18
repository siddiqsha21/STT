import sys
sys.stdout.reconfigure(encoding='utf-8')
from faster_whisper import WhisperModel

model = WhisperModel(
    "large-v3",
    device="cpu",
    compute_type="int8"
)

segments, info = model.transcribe(
    r"C:\Users\Siddiqsha\Documents\TELECOM\VOICES\Input_1.wav",
    language="hi",
    beam_size=10,
    best_of=10,
    temperature=0.0,
    vad_filter=False,
    condition_on_previous_text=False
)

segments = list(segments)

print("Segments:", len(segments))

text = ""

for s in segments:
    print(f"[{s.start:.2f}-{s.end:.2f}] {s.text}")
    text += s.text + " "

print("\nFINAL TEXT:")
print(text)