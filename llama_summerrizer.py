
import json
import urllib.request
import urllib.error
from pathlib import Path

# ---------------------------------
# CONFIGURATION
# ---------------------------------

MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/generate"

INPUT_FILE = Path("D:/input.txt")
OUTPUT_FILE = Path("D:/output.txt")

CHUNK_SIZE = 3000


# ---------------------------------
# CALL LLAMA MODEL
# ---------------------------------

def call_llama(prompt):

    data = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3
        }
    }

    request_data = json.dumps(data).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))

        return result["response"]

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Cannot connect to Ollama. Check whether Ollama is running."
        ) from error


# ---------------------------------
# READ DOCUMENT
# ---------------------------------

def read_document():

    if not INPUT_FILE.exists():
        raise FileNotFoundError("input.txt was not found.")

    text = INPUT_FILE.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("The input document is empty.")

    return text


# ---------------------------------
# SPLIT DOCUMENT INTO CHUNKS
# ---------------------------------

def split_document(text, chunk_size=CHUNK_SIZE):

    words = text.split()
    chunks = []

    current_chunk = []
    current_length = 0

    for word in words:

        word_length = len(word) + 1

        if current_length + word_length > chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0

        current_chunk.append(word)
        current_length += word_length

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ---------------------------------
# SUMMARIZE EACH CHUNK
# ---------------------------------

def summarize_chunks(chunks):

    summaries = []

    for index, chunk in enumerate(chunks, start=1):

        print(f"\nSummarizing section {index}/{len(chunks)}...")

        prompt = f"""
        You are a professional document summarization assistant.

        Summarize the following document section.

        Requirements:
        1. Identify the important information.
        2. Preserve important facts and figures.
        3. Remove unnecessary repetition.
        4. Do not invent information.
        5. Use clear and simple language.

        DOCUMENT SECTION:

        {chunk}

        SUMMARY:
        """

        summary = call_llama(prompt)

        summaries.append(summary)

    return summaries


# ---------------------------------
# GENERATE FINAL SUMMARY
# ---------------------------------

def generate_final_summary(summaries):

    combined_text = "\n\n".join(summaries)

    prompt = f"""
    You are an expert document summarizer.

    Create a consolidated summary using the
    following section summaries.

    Structure your answer into:

    1. Document Overview
    2. Main Points
    3. Important Facts and Figures
    4. Key Findings
    5. Final Conclusion

    Do not introduce facts that are not present
    in the supplied summaries.

    SECTION SUMMARIES:

    {combined_text}

    FINAL SUMMARY:
    """

    return call_llama(prompt)


# ---------------------------------
# SAVE SUMMARY
# ---------------------------------

def save_summary(summary):

    OUTPUT_FILE.write_text(summary, encoding="utf-8")

    print("\nSummary saved successfully!")
    print("Output file:", OUTPUT_FILE.resolve())


# ---------------------------------
# MAIN PROGRAM
# ---------------------------------

def main():

    print("=" * 50)
    print("       LLAMA DOCUMENT SUMMARIZER")
    print("=" * 50)

    try:

        print("\nReading document...")

        document = read_document()

        print("Total characters:", len(document))

        chunks = split_document(document)

        print("Total sections:", len(chunks))

        summaries = summarize_chunks(chunks)

        print("\nGenerating final summary...")

        final_summary = generate_final_summary(summaries)

        save_summary(final_summary)

        print("\n" + "=" * 50)
        print("FINAL DOCUMENT SUMMARY")
        print("=" * 50)

        print(final_summary)

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":
    main()
