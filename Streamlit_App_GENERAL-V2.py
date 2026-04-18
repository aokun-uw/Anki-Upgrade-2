import streamlit as st
import json
import fitz  # PyMuPDF
import genanki
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rapidfuzz import fuzz
import concurrent.futures
import tempfile
import os
import hashlib
import re

# --- Page Configuration ---
st.set_page_config(page_title="NextGen UBE Comprehensive Flashcard Generator", page_icon="⚖️")
st.title("NextGen UBE Comprehensive Flashcard Generator")
st.write("Upload your outline, select your card types, enter your OpenAI API key, and instantly generate an Anki deck.")

# ===========================================================================
# CONSTANTS
# ===========================================================================

# Minimum average characters per page before we warn about a scanned/image PDF.
MIN_CHARS_PER_PAGE = 100

# Fuzzy-match threshold (0–100). Questions scoring at or above this against an
# already-kept card of the same type are treated as duplicates and dropped.
DUPLICATE_SIMILARITY_THRESHOLD = 85

BADGE_COLORS = {
    "Black Letter Law":       "#1a6bb5",
    "Mini-Hypo":              "#7b4ea0",
    "Lawyering Skill":        "#1e8a4c",
    "Multiple Choice":        "#b85c00",
    "Distinction/Comparison": "#8b0000",
}

ALL_CARD_TYPES = [
    "Black Letter Law",
    "Mini-Hypo",
    "Lawyering Skill",
    "Multiple Choice",
    "Distinction/Comparison",
]

# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

def stable_id(seed_str):
    """Generate a stable integer ID from a string via MD5 (for genanki IDs)."""
    return int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)


def strip_html(text):
    """Remove HTML tags so fuzzy matching operates on plain text only."""
    return re.sub(r"<[^>]+>", " ", text).strip()


# ---------------------------------------------------------------------------
# PDF Extraction & Quality Guard
# ---------------------------------------------------------------------------

def extract_text_from_pdf_bytes(file_bytes):
    """
    Extract text from a PDF.
    Returns (text, page_count, avg_chars_per_page).
    """
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    page_count = len(doc)
    avg_chars  = len(text) / page_count if page_count > 0 else 0
    return text, page_count, avg_chars


def check_pdf_quality(avg_chars_per_page, page_count):
    """
    Evaluate the text density of the extracted PDF.
    Returns (severity, message) where severity is 'ok', 'warn', or 'error'.

    - 'error'  → almost certainly a scanned image; safe to abort.
    - 'warn'   → sparse but possibly usable; let the user decide.
    - 'ok'     → text density looks fine; proceed normally.
    """
    if avg_chars_per_page < MIN_CHARS_PER_PAGE * 0.25:      # < ~25 chars/page
        return (
            "error",
            f"⛔ This PDF appears to be a **scanned image** — only "
            f"**{avg_chars_per_page:.0f} characters per page** were extracted "
            f"(minimum expected: {MIN_CHARS_PER_PAGE}). PyMuPDF cannot read "
            f"image-based PDFs. Please run the file through an OCR tool "
            f"(e.g., Adobe Acrobat, Tesseract, or Smallpdf) and re-upload "
            f"the text-based version."
        )
    if avg_chars_per_page < MIN_CHARS_PER_PAGE:              # 25–100 chars/page
        return (
            "warn",
            f"⚠️ This PDF has unusually sparse text — "
            f"**{avg_chars_per_page:.0f} characters per page** on average "
            f"across {page_count} pages. The document may be partially scanned "
            f"or contain mostly images. Card quality could be poor. You can "
            f"proceed, but consider uploading a cleaner text-based PDF."
        )
    return ("ok", "")


# ---------------------------------------------------------------------------
# Text Chunking
# ---------------------------------------------------------------------------

def chunk_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=300,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return text_splitter.split_text(text)


# ---------------------------------------------------------------------------
# Flashcard Generation
# ---------------------------------------------------------------------------

def generate_flashcards(text, api_key, selected_types):
    client = OpenAI(api_key=api_key)

    instructions    = []
    format_examples = []

    if selected_types["Black Letter Law"]:
        instructions.append(
            "BLACK LETTER LAW\n"
            "- Clear, testable rule\n"
            "- Include elements if applicable"
        )
        format_examples.append("""\
        {
            "type": "Black Letter Law",
            "question": "...",
            "answer": "..."
        }""")

    if selected_types["Mini-Hypo"]:
        instructions.append(
            "MINI-HYPO (Issue Spotting)\n"
            "- 2 to 3 sentence fact pattern\n"
            "- Must force identification of the legal issue\n"
            "- Include a short \"ISSUE HINT\" pointing to the tested concept"
        )
        format_examples.append("""\
        {
            "type": "Mini-Hypo",
            "question": "Fact pattern...<br><br><b>Issue Hint:</b> ...",
            "answer": "Short explanation applying the rule"
        }""")

    if selected_types["Lawyering Skill"]:
        instructions.append(
            "LAWYERING SKILL\n"
            "- Practical question (client advice, litigation strategy, missing facts)"
        )
        format_examples.append("""\
        {
            "type": "Lawyering Skill",
            "question": "Client scenario or missing facts...",
            "answer": "Practical advice or litigation strategy based on the rule"
        }""")

    if selected_types["Multiple Choice"]:
        instructions.append(
            "MULTIPLE CHOICE (CRITICAL)\n"
            "- Realistic bar-style question\n"
            "- 4 plausible answer choices (A, B, C, D)\n"
            "- Include:\n"
            "  - Correct answer\n"
            "  - Explanation WHY correct\n"
            "  - Explanation WHY EACH wrong answer is wrong\n"
            "- Include a COMMON TRAP being tested"
        )
        format_examples.append("""\
        {
            "type": "Multiple Choice",
            "question": "Scenario...<br><br>A) ...<br>B) ...<br>C) ...<br>D) ...",
            "answer": "<b>Correct Answer: C</b><br><br><b>Why correct:</b> ...<br><br><b>Why A is wrong:</b> ...<br><b>Why B is wrong:</b> ...<br><b>Why D is wrong:</b> ...<br><br><b>Trap:</b> ..."
        }""")

    if selected_types["Distinction/Comparison"]:
        instructions.append(
            "DISTINCTION/COMPARISON\n"
            "- Directly compare two related but distinct rules, doctrines, or concepts\n"
            "- Front: pose a 'Distinguish X from Y' or 'Compare X and Y' question\n"
            "- Back: side-by-side breakdown of key differences and any shared elements\n"
            "- Focus on pairs examiners use as distractors (e.g., assault vs. battery, "
            "express vs. implied warranty, larceny vs. embezzlement)"
        )
        format_examples.append("""\
        {
            "type": "Distinction/Comparison",
            "question": "Distinguish [Concept A] from [Concept B].",
            "answer": "<b>[Concept A]:</b> ...<br><br><b>[Concept B]:</b> ...<br><br><b>Key Difference:</b> ...<br><br><b>Common Element (if any):</b> ..."
        }""")

    instructions_text = "\n\n".join(instructions)
    format_text       = ",\n".join(format_examples)

    prompt = f"""
You are a top UBE NextGen bar exam tutor and former bar exam grader.

Your task is to convert the material into HIGH-YIELD, EXAM-FOCUSED flashcards.

For EACH major rule or concept, generate ONLY the following types of flashcards:

{instructions_text}

IMPORTANT REQUIREMENTS:
- Focus on highly tested distinctions and edge cases
- Prioritize rules that are frequently tested on the bar
- Make distractors realistic (not obviously wrong)
- Keep answers concise but precise
- Avoid fluff
- Limit to 8 to 12 high-quality rule sets per chunk.

FORMAT:
Return ONLY valid JSON in this structure:

{{
    "flashcards": [
{format_text}
    ]
}}

TEXT:
{text}
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Duplicate Detection
# ---------------------------------------------------------------------------

def deduplicate_flashcards(cards, threshold=DUPLICATE_SIMILARITY_THRESHOLD):
    """
    Remove near-duplicate cards using fuzzy string matching on question text.

    Design decisions:
      - HTML is stripped before comparison so formatting differences between
        otherwise identical questions don't accidentally preserve duplicates.
      - token_set_ratio is used instead of simple ratio because it is robust
        to word-order variation and minor rephrasing — common when the same
        legal rule is restated across overlapping text chunks.
      - Comparisons are scoped within the same card type. A Black Letter Law
        card and a Mini-Hypo with very similar wording serve different study
        purposes and are intentionally kept as separate cards.
      - The first occurrence of any near-duplicate pair is always kept;
        subsequent near-matches are dropped.

    Returns (deduplicated_card_list, number_of_cards_removed).
    """
    kept_questions_by_type: dict[str, list[str]] = {t: [] for t in ALL_CARD_TYPES}
    kept_questions_by_type["Other"] = []

    deduped = []
    removed = 0

    for card in cards:
        c_type  = card.get("type", "Other")
        q_plain = strip_html(card.get("question", ""))
        bucket  = kept_questions_by_type.get(c_type, kept_questions_by_type["Other"])

        is_duplicate = any(
            fuzz.token_set_ratio(q_plain, kept_q) >= threshold
            for kept_q in bucket
        )

        if is_duplicate:
            removed += 1
        else:
            bucket.append(q_plain)
            deduped.append(card)

    return deduped, removed


# ---------------------------------------------------------------------------
# Anki Deck Builder
# ---------------------------------------------------------------------------

def create_anki_deck_bytes(flashcards_list, deck_name):
    """Build a single .apkg file containing all provided cards."""
    model_id = stable_id(f"model_{deck_name}")
    deck_id  = stable_id(f"deck_{deck_name}")

    my_model = genanki.Model(
        model_id,
        "NextGen Bar Model",
        fields=[{"name": "Question"}, {"name": "Answer"}],
        templates=[{
            "name": "Card 1",
            "qfmt": '<div class="card">{{Question}}</div>',
            "afmt": '{{FrontSide}}<hr id="answer"><div class="card">{{Answer}}</div>',
        }],
        css=(
            ".card { font-family: Arial; font-size: 20px; text-align: left; "
            "background-color: white; padding: 20px; line-height: 1.5; } "
            "b { color: #2e6da4; }"
        )
    )

    my_deck = genanki.Deck(deck_id, deck_name)

    for card in flashcards_list:
        c_type = card.get("type", "General")
        tags = [
            "NextGen_UBE",
            c_type.replace(" ", "_").replace("-", "_").replace("/", "_"),
            deck_name.replace(" ", "_").replace("[", "").replace("]", "")
        ]
        if c_type == "Multiple Choice":        tags.append("MCQ")
        if c_type == "Mini-Hypo":              tags.append("IssueSpotting")
        if c_type == "Lawyering Skill":        tags.append("PracticalSkill")
        if c_type == "Distinction/Comparison": tags.append("Distinction")

        my_note = genanki.Note(
            model=my_model,
            fields=[card.get("question", ""), card.get("answer", "")],
            tags=tags
        )
        my_deck.add_note(my_note)

    fd, path = tempfile.mkstemp(suffix=".apkg")
    try:
        genanki.Package(my_deck).write_to_file(path)
        with open(path, "rb") as f:
            deck_bytes = f.read()
    finally:
        os.close(fd)
        os.remove(path)

    return deck_bytes


# ---------------------------------------------------------------------------
# Card Count Breakdown Table
# ---------------------------------------------------------------------------

def render_card_count_breakdown(cards, removed_count=0):
    """
    Render an HTML summary table showing card counts by type,
    total after deduplication, and duplicates removed.
    """
    st.markdown("### 📊 Card Breakdown")

    counts = {t: 0 for t in ALL_CARD_TYPES}
    for card in cards:
        c_type = card.get("type", "")
        if c_type in counts:
            counts[c_type] += 1

    rows = []
    for c_type in ALL_CARD_TYPES:
        n = counts[c_type]
        if n == 0:
            continue
        color = BADGE_COLORS.get(c_type, "#555555")
        badge = (
            f'<span style="background:{color}; color:white; padding:2px 9px; '
            f'border-radius:10px; font-size:12px; font-weight:bold;">{c_type}</span>'
        )
        rows.append(
            f"<tr>"
            f"<td style='padding:5px 8px;'>{badge}</td>"
            f"<td style='text-align:center; padding:5px 8px;'><b>{n}</b></td>"
            f"</tr>"
        )

    # Total row
    total = len(cards)
    rows.append(
        f"<tr style='border-top:2px solid #ccc;'>"
        f"<td style='padding:6px 8px;'><b>Total (after deduplication)</b></td>"
        f"<td style='text-align:center; padding:6px 8px;'><b>{total}</b></td>"
        f"</tr>"
    )

    # Duplicates removed row — always shown so users know the step ran
    dup_color = "#c0392b" if removed_count > 0 else "#888888"
    dup_label = f"{removed_count} removed" if removed_count > 0 else "none found"
    rows.append(
        f"<tr>"
        f"<td style='padding:5px 8px; color:{dup_color};'>↳ Duplicates removed</td>"
        f"<td style='text-align:center; padding:5px 8px; color:{dup_color};'>{dup_label}</td>"
        f"</tr>"
    )

    table_html = f"""
    <table style="width:100%; border-collapse:collapse; font-size:15px; margin-top:8px;">
      <thead>
        <tr style="border-bottom:2px solid #ddd;">
          <th style="text-align:left; padding:6px 8px;">Card Type</th>
          <th style="text-align:center; padding:6px 8px;">Count</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows)}
      </tbody>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Card Preview
# ---------------------------------------------------------------------------

def render_card_preview(cards):
    """Render the first 5 generated cards inside an expander for quality review."""
    preview_cards = cards[:5]
    st.markdown("### 🔍 Card Preview (first 5 cards)")
    st.caption(
        "Review these before downloading to confirm quality. "
        "HTML formatting reflects how cards will appear in Anki."
    )

    with st.expander("Click to expand card preview", expanded=True):
        for i, card in enumerate(preview_cards, start=1):
            card_type   = card.get("type", "Unknown")
            badge_color = BADGE_COLORS.get(card_type, "#555555")

            st.markdown(
                f'<span style="background-color:{badge_color}; color:white; '
                f'padding:3px 10px; border-radius:12px; font-size:13px; '
                f'font-weight:bold;">{card_type}</span>',
                unsafe_allow_html=True
            )

            col_q, col_a = st.columns(2)
            with col_q:
                st.markdown("**Front (Question)**")
                st.markdown(
                    f'<div style="background:#f0f4fa; border-left:4px solid {badge_color}; '
                    f'padding:12px; border-radius:6px; font-size:14px; line-height:1.6;">'
                    f'{card.get("question", "")}</div>',
                    unsafe_allow_html=True
                )
            with col_a:
                st.markdown("**Back (Answer)**")
                st.markdown(
                    f'<div style="background:#f9f9f9; border-left:4px solid #aaa; '
                    f'padding:12px; border-radius:6px; font-size:14px; line-height:1.6;">'
                    f'{card.get("answer", "")}</div>',
                    unsafe_allow_html=True
                )

            if i < len(preview_cards):
                st.markdown("---")


# ===========================================================================
# MAIN APP INTERFACE
# ===========================================================================

user_api_key = st.text_input(
    "Enter your OpenAI API Key:",
    type="password",
    help="Your key is not saved or stored anywhere."
)
deck_title = st.text_input(
    "What is the subject or deck name?",
    "July 2026 WA NextGen - [Subject]"
)
uploaded_file = st.file_uploader("Upload your PDF Outline", type=["pdf"])

# ── Card Type Selection ─────────────────────────────────────────────────────
st.write("### Select Card Types to Generate:")
col1, col2, col3 = st.columns(3)
with col1:
    gen_bll  = st.checkbox("Black Letter Law",           value=True)
    gen_hypo = st.checkbox("Mini-Hypo (Issue Spotting)", value=True)
with col2:
    gen_skill = st.checkbox("Lawyering Skill", value=True)
    gen_mcq   = st.checkbox("Multiple Choice", value=True)
with col3:
    gen_dist = st.checkbox("Distinction/Comparison", value=True)

selected_types = {
    "Black Letter Law":       gen_bll,
    "Mini-Hypo":              gen_hypo,
    "Lawyering Skill":        gen_skill,
    "Multiple Choice":        gen_mcq,
    "Distinction/Comparison": gen_dist,
}

# ── Output Options ──────────────────────────────────────────────────────────
st.write("### Output Options:")
col_opt1, col_opt2 = st.columns(2)

with col_opt1:
    separate_decks = st.checkbox(
        "Generate a separate .apkg deck for each card type",
        value=False,
        help=(
            "When checked, you will get one download button per selected card type. "
            "Useful if you want to study different card types on different Anki schedules."
        )
    )

with col_opt2:
    run_deduplication = st.checkbox(
        "Remove duplicate / near-duplicate cards",
        value=True,
        help=(
            f"Uses fuzzy string matching to detect cards whose questions are "
            f"{DUPLICATE_SIMILARITY_THRESHOLD}%+ similar within the same card type "
            f"and removes later occurrences. Recommended when processing longer outlines."
        )
    )

# ── Generate Button ─────────────────────────────────────────────────────────
if st.button("Generate Anki Deck"):

    # Validation
    if not user_api_key:
        st.error("Please enter your OpenAI API key.")
    elif not uploaded_file:
        st.error("Please upload a PDF file.")
    elif "[Subject]" in deck_title:
        st.error("Please replace '[Subject]' with the actual subject matter of your outline.")
    elif not any(selected_types.values()):
        st.error("Please select at least one type of flashcard to generate.")

    else:
        # ── Step 1: PDF extraction & quality guard ────────────────────────────
        st.info("Extracting text from PDF...")
        pdf_bytes = uploaded_file.read()
        extracted_text, page_count, avg_chars = extract_text_from_pdf_bytes(pdf_bytes)

        severity, quality_msg = check_pdf_quality(avg_chars, page_count)

        if severity == "error":
            # Hard stop — scanned PDF; card generation would produce junk.
            st.error(quality_msg)
            st.stop()

        elif severity == "warn":
            # Soft warning — show the risk but allow the user to proceed.
            st.warning(quality_msg)
            st.info(
                f"Proceeding anyway. Extracted **{len(extracted_text):,} characters** "
                f"across {page_count} pages."
            )

        else:
            # All clear.
            st.success(
                f"✅ PDF extracted successfully — "
                f"**{len(extracted_text):,} characters** across {page_count} pages "
                f"({avg_chars:.0f} chars/page)."
            )

        # ── Step 2: Chunk & generate ──────────────────────────────────────────
        chunks       = chunk_text(extracted_text)
        total_chunks = len(chunks)
        st.info(f"Processing {total_chunks} sections of text. This may take a few minutes...")

        progress_bar    = st.progress(0)
        all_flashcards  = []
        failed_chunks   = []   # CPython list.append is thread-safe
        completed_count = [0]  # mutable wrapper for cross-thread counter

        def process_chunk(chunk_index_and_data):
            chunk_index, chunk_data = chunk_index_and_data
            try:
                cards = generate_flashcards(
                    chunk_data, user_api_key, selected_types
                ).get("flashcards", [])
                return cards
            except Exception as e:
                failed_chunks.append((chunk_index, str(e)))
                return []

        indexed_chunks = list(enumerate(chunks, start=1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(process_chunk, item): item
                for item in indexed_chunks
            }
            for future in concurrent.futures.as_completed(futures):
                cards = future.result()
                if cards:
                    all_flashcards.extend(cards)
                completed_count[0] += 1
                progress_bar.progress(completed_count[0] / total_chunks)

        # ── Step 3: Chunk failure reporting ───────────────────────────────────
        if failed_chunks:
            st.warning(
                f"⚠️ **{len(failed_chunks)} of {total_chunks}** section(s) failed and were "
                f"skipped (usually an API rate-limit or malformed response). Cards were "
                f"generated from the remaining "
                f"**{total_chunks - len(failed_chunks)}** sections.\n\n"
                f"**Failed sections:** {', '.join(str(i) for i, _ in failed_chunks)}"
            )

        if all_flashcards:
            raw_count = len(all_flashcards)

            # ── Step 4: Duplicate detection ───────────────────────────────────
            removed_count = 0
            if run_deduplication:
                with st.spinner(
                    f"Scanning {raw_count} cards for near-duplicates "
                    f"(threshold: {DUPLICATE_SIMILARITY_THRESHOLD}%)..."
                ):
                    all_flashcards, removed_count = deduplicate_flashcards(all_flashcards)

            final_count = len(all_flashcards)

            st.success(
                f"✅ Generation complete — "
                f"**{raw_count}** cards generated, "
                f"**{removed_count}** duplicate(s) removed, "
                f"**{final_count}** cards ready for download."
            )

            # ── Step 5: Card count breakdown table ────────────────────────────
            render_card_count_breakdown(all_flashcards, removed_count=removed_count)

            st.markdown("---")

            # ── Step 6: Card preview ──────────────────────────────────────────
            render_card_preview(all_flashcards)

            st.markdown("---")

            # ── Step 7: Download ──────────────────────────────────────────────
            st.markdown("### 📥 Download Your Deck(s)")

            if separate_decks:
                active_types = [t for t, enabled in selected_types.items() if enabled]
                for card_type in active_types:
                    type_cards = [c for c in all_flashcards if c.get("type") == card_type]
                    if not type_cards:
                        st.caption(f"No cards generated for **{card_type}** — skipping.")
                        continue

                    type_suffix    = card_type.replace(" ", "_").replace("/", "_")
                    type_deck_name = f"{deck_title} [{type_suffix}]"
                    type_deck_file = create_anki_deck_bytes(type_cards, deck_name=type_deck_name)
                    safe_filename  = f"{deck_title.replace(' ', '_')}_{type_suffix}.apkg"

                    st.download_button(
                        label=f"📥 Download: {card_type} ({len(type_cards)} cards)",
                        data=type_deck_file,
                        file_name=safe_filename,
                        mime="application/octet-stream",
                        key=f"download_{type_suffix}"
                    )
            else:
                deck_file = create_anki_deck_bytes(all_flashcards, deck_name=deck_title)
                st.download_button(
                    label=f"📥 Download Combined Deck ({final_count} cards)",
                    data=deck_file,
                    file_name=f"{deck_title.replace(' ', '_')}.apkg",
                    mime="application/octet-stream"
                )

        else:
            st.error(
                "No flashcards were generated. "
                "Check your API key and confirm the PDF contains readable text."
            )
