"""
Export humanized output to APA 7th Edition formatted DOCX.
Uses the ORIGINAL input_extracted.txt for clean structure,
but reads humanized_output.txt for the transformed body text.
"""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn


def set_font(run, name="Times New Roman", size=12, bold=False, italic=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def set_paragraph_apa(paragraph, space_after=Pt(0), space_before=Pt(0),
                      line_spacing=2.0, alignment=WD_ALIGN_PARAGRAPH.LEFT,
                      first_line_indent=None):
    fmt = paragraph.paragraph_format
    fmt.space_after = space_after
    fmt.space_before = space_before
    fmt.line_spacing = line_spacing
    fmt.alignment = alignment
    if first_line_indent is not None:
        fmt.first_line_indent = first_line_indent


def add_apa_heading(doc, text, level=1):
    """Add APA-style heading."""
    if level == 1:
        # Level 1: Centered, Bold, Title Case
        p = doc.add_paragraph()
        set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
        run = p.add_run(text)
        set_font(run, bold=True)
    elif level == 2:
        # Level 2: Left-aligned, Bold
        p = doc.add_paragraph()
        set_paragraph_apa(p)
        run = p.add_run(text)
        set_font(run, bold=True)
    elif level == 3:
        # Level 3: Left-aligned, Bold, Italic
        p = doc.add_paragraph()
        set_paragraph_apa(p, first_line_indent=Inches(0.5))
        run = p.add_run(text)
        set_font(run, bold=True, italic=True)
    return p


def add_body_paragraph(doc, text, indent=True):
    """Add APA body paragraph with 0.5in first-line indent, double-spaced."""
    p = doc.add_paragraph()
    set_paragraph_apa(
        p,
        first_line_indent=Inches(0.5) if indent else None,
    )
    run = p.add_run(text.strip())
    set_font(run)
    return p


def add_title_page(doc, title, subtitle, group, ref_info, programme, hub, date, assignment):
    """Create APA title page."""
    # Add several blank lines to push content to center-ish
    for _ in range(4):
        p = doc.add_paragraph()
        set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
        run = p.add_run("")
        set_font(run)

    # Title
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(title)
    set_font(run, bold=True, size=14)

    # Subtitle
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(subtitle)
    set_font(run, italic=True, size=12)

    # Case study line
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run('Case Study: Leadership Sense-Making Process')
    set_font(run, size=12)

    # Learning subtitle
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run('"Learning from Nations that Chose a Different Path"')
    set_font(run, italic=True, size=12)

    # Group
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(group)
    set_font(run, bold=True, size=12)

    # Blank line
    doc.add_paragraph()

    # Ref info
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(ref_info)
    set_font(run, size=10)

    # Programme
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(programme)
    set_font(run, size=12)

    # Hub
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(hub)
    set_font(run, size=12)

    # Date
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(date)
    set_font(run, size=12)

    # Assignment
    p = doc.add_paragraph()
    set_paragraph_apa(p, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    run = p.add_run(assignment)
    set_font(run, italic=True, size=11)

    doc.add_page_break()


def parse_original_structure(filepath):
    """
    Parse the original input_extracted.txt to get the clean structure
    (section headers, subsection headers, paragraph breaks).
    Returns a list of (type, text) tuples.
    """
    text = Path(filepath).read_text(encoding="utf-8")
    lines = text.split("\n")

    elements = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        # Skip the title page / TOC header lines (we handle those separately)
        if line in ("TRANSFORMATIONAL LEADERSHIP CONVERSATIONS",
                    "From Victims of History, to Authors of the Next Chapter",
                    "Case Study: Leadership Sense-Making Process",
                    '"Learning from Nations that Chose a Different Path"',
                    "Group 1: South Korea & Taiwan",
                    "Nyanza Region Youth Leaders Programme",
                    "Youth Leadership & Innovation Hub, KISE",
                    "March 2026",
                    "Assignment for Day 1 - Presentation at the Beginning of Day 2",
                    "TABLE OF CONTENTS"):
            i += 1
            continue

        if line.startswith("NITA Ref."):
            i += 1
            continue

        # TOC entries (lines like "1. Historical Background..." with page numbers)
        if re.match(r'^\d{1,2}\.\s+.+\.\.*\s*\d+$', line):
            i += 1
            continue

        # References section header
        if line == "References":
            elements.append(("h1", "References"))
            i += 1
            continue

        # Level 1 headings: "1. Historical Background and Turning Points"
        m = re.match(r'^(\d{1,2})\.\s+(.+)$', line)
        if m and len(line) < 100 and not line[0].isdigit() or (m and len(m.group(2).split()) <= 12):
            if m:
                elements.append(("h1", f"{m.group(1)}. {m.group(2)}"))
                i += 1
                continue

        # Level 2 headings: "1.1 South Korea: From Devastation..."
        m2 = re.match(r'^(\d{1,2}\.\d{1,2})\s+(.+)$', line)
        if m2 and len(line) < 120:
            elements.append(("h2", f"{m2.group(1)} {m2.group(2)}"))
            i += 1
            continue

        # Level 3 headings: lines that are short and look like sub-headings
        # e.g. "Pillar 1: Agricultural Transformation"
        # e.g. "High-Impact Programs and Initiatives:"
        # e.g. "Manufacturing and Heavy Industry:"
        if (line.endswith(":") and len(line) < 80) or \
           re.match(r'^(Pillar \d|Truth \d|Lesson \d|Behavior \d|Systemic Change \d)', line):
            elements.append(("h3", line))
            i += 1
            continue

        if re.match(r'^(9\.1|9\.2|6\.1|6\.2|6\.3|12\.1|12\.2|12\.3|14\.1|14\.2|5\.1|5\.2|5\.3)\s+', line):
            elements.append(("h2", line))
            i += 1
            continue

        # Body paragraph
        elements.append(("body", line))
        i += 1

    return elements


def parse_humanized_text(filepath):
    """
    Parse the humanized output into paragraphs by splitting on known
    section boundaries. Returns raw text for body content.
    """
    text = Path(filepath).read_text(encoding="utf-8")
    return text


def build_body_from_humanized(humanized_text):
    """
    Split the big humanized blob into sections using regex on known headers.
    Returns list of (type, text).
    """
    elements = []

    # Major section patterns to split on
    # We'll use a regex that finds section headers in the blob
    section_patterns = [
        (r'(?:^|\s)(1\.\s+Historical Background and Turning Points)\s', 'h1'),
        (r'(?:^|\s)(1\.1\s+South Korea:\s*From Devastation to Dynamism)\s', 'h2'),
        (r'(?:^|\s)(1\.2\s+Taiwan:\s*From Colonial Legacy to Economic Miracle)\s', 'h2'),
        (r'(?:^|\s)(2\.\s+Key Sectors Driving National Transformation)\s', 'h1'),
        (r'(?:^|\s)(2\.1\s+South Korea.s Transformation Sectors)\s', 'h2'),
        (r'(?:^|\s)(2\.2\s+Taiwan.s Transformation Sectors)\s', 'h2'),
        (r'(?:^|\s)(3\.\s+(?:Key|Critical)\s+Actors in Transformation)\s', 'h1'),
        (r'(?:^|\s)(3\.1\s+South Korea.s Key Actors)\s', 'h2'),
        (r'(?:^|\s)(3\.2\s+Taiwan.s Key Actors)\s', 'h2'),
        (r'(?:^|\s)(4\.\s+Values Underpinning National Transformation)\s', 'h1'),
        (r'(?:^|\s)(4\.1\s+Confucian Values and Collectivism)\s', 'h2'),
        (r'(?:^|\s)(4\.2\s+National Unity and Purpose)\s', 'h2'),
        (r'(?:^|\s)(5\.\s+Comparison (?:and|&) Contrast with Kenya)\s', 'h1'),
        (r'(?:^|\s)(5\.1\s+Starting Points and Historical Context)\s', 'h2'),
        (r'(?:^|\s)(5\.2\s+Key Differences in Progress Strategies)\s', 'h2'),
        (r'(?:^|\s)(5\.3\s+Middle Income Trap Considerations)\s', 'h2'),
        (r'(?:^|\s)(6\.\s+Kenya.s Development Phase Assessment)\s', 'h1'),
        (r'(?:^|\s)(6\.1\s+Framework:\s*The Four Phases of National Transformation)\s', 'h2'),
        (r'(?:^|\s)(6\.2\s+Assessment:\s*Kenya.s Current Phase)\s', 'h2'),
        (r'(?:^|\s)(6\.3\s+The Five Pillars of Kenya.s Economy(?::\s*Detailed Look)?)\s', 'h2'),
        (r'(?:^|\s)(7\.\s+Core Lessons (?:Emerging from|for) (?:This Case Study|Kenya.s Transformation))\s', 'h1'),
        (r'(?:^|\s)(8\.\s+The Elephant in the Room:\s*Uncomfortable Truths[^\n]*)\s', 'h1'),
        (r'(?:^|\s)(9\.\s+Gen Z.s Contribution to Kenya.s Current State)\s', 'h1'),
        (r'(?:^|\s)(9\.1\s+Positive Contributions)\s', 'h2'),
        (r'(?:^|\s)(9\.2\s+Areas Requiring Self-Reflection)\s', 'h2'),
        (r'(?:^|\s)(10\.\s+Top Three Systemic Changes Kenya Must Prioritize)\s', 'h1'),
        (r'(?:^|\s)(11\.\s+Top Three Leadership Behaviors Gen Z Must Adopt)\s', 'h1'),
        (r'(?:^|\s)(12\.\s+(?:Immediate )?Practical Actions at All Levels)\s', 'h1'),
        (r'(?:^|\s)(12\.1\s+Population Level Action[^\n]*)\s', 'h2'),
        (r'(?:^|\s)(12\.2\s+Institutional Level Action[^\n]*)\s', 'h2'),
        (r'(?:^|\s)(12\.3\s+Policy Level Action[^\n]*)\s', 'h2'),
        (r'(?:^|\s)(13\.\s+Ten Creative Programs Advancing Kenya.s (?:Overhaul|Transformation))\s', 'h1'),
        (r'(?:^|\s)(14\.\s+Lessons Kenya Can Realistically Adopt or Avoid)\s', 'h1'),
        (r'(?:^|\s)(14\.1\s+Lessons to\.?\s*Adopt)\s', 'h2'),
        (r'(?:^|\s)(14\.2\s+Lessons to Avoid)\s', 'h2'),
        (r'(?:^|\s)(15\.\s+Our Responsibility if Kenya Fails)\s', 'h1'),
        (r'(?:^|\s)(References)\s', 'h1'),
    ]

    # Find all header positions
    markers = []
    for pattern, level in section_patterns:
        for m in re.finditer(pattern, humanized_text):
            markers.append((m.start(), m.end(), m.group(1).strip(), level))

    # Sort by position
    markers.sort(key=lambda x: x[0])

    # Remove the title page / TOC from start (everything before first real section header)
    if not markers:
        elements.append(("body", humanized_text))
        return elements

    # Preamble (title page etc) - skip it, we build our own title page
    # Extract sections between markers
    for i, (start, end, header_text, level) in enumerate(markers):
        elements.append((level, header_text))

        # Body text between this header end and next header start
        if i + 1 < len(markers):
            body = humanized_text[end:markers[i + 1][0]]
        else:
            body = humanized_text[end:]

        body = body.strip()
        if body:
            # Clean up entity hash placeholders
            body = re.sub(r'__ENT_[a-f0-9]+__', '', body)
            # Split into paragraphs on double newline
            paragraphs = re.split(r'\n\s*\n', body)
            for para in paragraphs:
                para = para.strip()
                if para:
                    # Further split very long text blobs into manageable paragraphs
                    # at sentence boundaries (every ~3-5 sentences)
                    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', para)
                    chunk = []
                    for sent in sentences:
                        chunk.append(sent)
                        if len(chunk) >= 4:
                            elements.append(("body", " ".join(chunk)))
                            chunk = []
                    if chunk:
                        elements.append(("body", " ".join(chunk)))

    return elements


def build_references(humanized_text):
    """Extract the references section and split into individual entries."""
    # Find "References" near the end
    ref_match = re.search(r'\bReferences\b', humanized_text)
    if not ref_match:
        return []

    ref_text = humanized_text[ref_match.end():].strip()

    # Clean up mangled conjunctions from humanizer
    ref_text = re.sub(r',\s*which means\s*', ' ', ref_text)
    ref_text = re.sub(r',\s*and\s+(?=[A-Z])', '. ', ref_text)
    ref_text = re.sub(r'\s*—\s*(?=[A-Z])', '. ', ref_text)
    ref_text = re.sub(r'\s*;\s*(?=[A-Z])', '. ', ref_text)

    # Split at reference boundaries (Author patterns)
    # Each reference starts with a capital letter author name
    entries = re.split(r'(?<=\.)\s+(?=[A-Z][a-z]+[\.,])', ref_text)

    cleaned = []
    for entry in entries:
        entry = entry.strip()
        if entry and len(entry) > 10:
            # Fix common artifacts
            entry = re.sub(r'__ENT_[a-f0-9]+__', '', entry)
            entry = re.sub(r'\s+', ' ', entry).strip()
            if not entry.endswith('.'):
                entry += '.'
            cleaned.append(entry)

    return cleaned


def create_apa_document():
    doc = Document()

    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    style.paragraph_format.line_spacing = 2.0

    # Set margins to 1 inch
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # APA running header with page numbers
    for section in doc.sections:
        header = section.header
        header.is_linked_to_previous = False
        hp = header.paragraphs[0] if header.paragraphs else header.add_paragraph(
        )
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        # Add page number field
        run = hp.add_run()
        set_font(run, size=12)
        fld_char1 = run._element.makeelement(
            qn('w:fldChar'), {qn('w:fldCharType'): 'begin'})
        run._element.append(fld_char1)
        run2 = hp.add_run()
        set_font(run2, size=12)
        instr = run2._element.makeelement(qn('w:instrText'), {})
        instr.text = ' PAGE '
        run2._element.append(instr)
        run3 = hp.add_run()
        set_font(run3, size=12)
        fld_char2 = run3._element.makeelement(
            qn('w:fldChar'), {qn('w:fldCharType'): 'end'})
        run3._element.append(fld_char2)

    # ─── Title Page ───
    add_title_page(
        doc,
        title="Transformational Leadership Conversations",
        subtitle="From Victims of History, to Authors of the Next Chapter",
        group="Group 1: South Korea & Taiwan",
        ref_info="NITA Ref. NO: NITA/TRN/963 | IHRM Ref No. C00343",
        programme="Nyanza Region Youth Leaders Programme",
        hub="Youth Leadership & Innovation Hub, KISE",
        date="March 2026",
        assignment="Assignment for Day 1 - Presentation at the Beginning of Day 2",
    )

    # ─── Table of Contents ───
    add_apa_heading(doc, "Table of Contents", level=1)

    toc_entries = [
        "1. Historical Background and Turning Points",
        "2. Key Sectors Driving National Transformation",
        "3. Critical Actors in Transformation",
        "4. Values Underpinning National Transformation",
        "5. Comparison with Kenya",
        "6. Kenya's Development Phase Assessment",
        "7. Core Lessons for Kenya's Transformation",
        "8. The Elephant in the Room: Uncomfortable Truths",
        "9. Gen Z's Contribution to Kenya's Current State",
        "10. Top Three Systemic Changes for Kenya",
        "11. Leadership Behaviors Gen Z Must Adopt",
        "12. Practical Actions at All Levels",
        "13. Innovative Programs Advancing Kenya",
        "14. Lessons to Adopt or Avoid",
        "15. Our Responsibility if Kenya Fails",
        "References",
    ]

    for entry in toc_entries:
        p = doc.add_paragraph()
        set_paragraph_apa(p, first_line_indent=None)
        run = p.add_run(entry)
        set_font(run)

    doc.add_page_break()

    # ─── Body Content ───
    humanized = Path("humanized_output.txt").read_text(encoding="utf-8")
    elements = build_body_from_humanized(humanized)

    in_references = False
    for etype, etext in elements:
        if etype == "h1" and etext == "References":
            in_references = True
            doc.add_page_break()
            add_apa_heading(doc, etext, level=1)
            continue

        if in_references:
            # Skip the mangled body paragraphs from the references section;
            # we'll add clean references below instead
            continue

        if etype == "h1":
            add_apa_heading(doc, etext, level=1)
        elif etype == "h2":
            add_apa_heading(doc, etext, level=2)
        elif etype == "h3":
            add_apa_heading(doc, etext, level=3)
        elif etype == "body":
            # Clean remaining artifacts
            etext = re.sub(r'__ENT_[a-f0-9]+__', '', etext)
            etext = re.sub(r'\s+', ' ', etext).strip()
            if etext:
                add_body_paragraph(doc, etext)

    # ─── References Page (APA hanging indent) ───
    # Build clean references from the ORIGINAL source file
    original_text = Path("input_extracted.txt").read_text(encoding="utf-8")
    ref_match = re.search(r'\nReferences\n', original_text)
    if ref_match:
        ref_text = original_text[ref_match.end():].strip()
        # Split individual references (each starts on a new line typically)
        ref_lines = [l.strip() for l in ref_text.split("\n") if l.strip()]
        for ref_entry in ref_lines:
            p = doc.add_paragraph()
            # APA hanging indent: no first-line indent, 0.5in left indent
            fmt = p.paragraph_format
            fmt.line_spacing = 2.0
            fmt.space_after = Pt(0)
            fmt.space_before = Pt(0)
            fmt.left_indent = Inches(0.5)
            fmt.first_line_indent = Inches(-0.5)  # hanging indent
            run = p.add_run(ref_entry)
            set_font(run)

    output_path = Path("humanized_output.docx")
    # If the file is locked (open in Word), save to an alternate name
    try:
        doc.save(str(output_path))
    except PermissionError:
        output_path = Path("humanized_output_v2.docx")
        doc.save(str(output_path))
    print(f"APA DOCX saved to: {output_path.resolve()}")


if __name__ == "__main__":
    create_apa_document()
