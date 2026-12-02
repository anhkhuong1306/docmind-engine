from collections.abc import Sequence

from app.rag.parsers import ParsedSection
from app.schemas.chunk import MetadataDict, TextChunk
from app.utils.text import normalize_text

# Priority order: paragraph -> line -> sentence -> clause -> word -> hard char fallback
DEFAULT_SEPARATOR: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
)


def _split_recursive(
    text: str,
    chunk_size: int,
    separators: tuple[str, ...],
) -> list[str]:
    """Recursively split text using progressively finer separator until pieces fit chunk_size."""
    
    if len(text) <= chunk_size:
        return [text]
    
    # Pick the first separator that actually appears in text
    sep = ""
    remaining_seps: tuple[str, ...] = ()
    for idx, candidate in enumerate(separators):
        if candidate == "" or candidate in text:
            sep = candidate
            remaining_seps = separators[idx + 1 :]
            break
        
    # Base case: no separator found (e.g. one giant token/URL) -> hard slice
    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    
    raw_parts = text.split(sep)
    # Re-attach separator to the end of each part (except the last) so punctuation is preserved
    parts = [
        f"{part}{sep}" if idx < len(raw_parts) - 1 else part
        for idx, part in enumerate(raw_parts)
        if part
    ]
    
    result: list[str] = []
    for part in parts:
        if len(part) <= chunk_size or not remaining_seps:
            result.append(part)
        else:
            result.extend(_split_recursive(part, chunk_size, remaining_seps))
    return result


def _merge_with_overlap(
    pieces: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Merge small pieces back up to chunk_size, carrying trailing pieces as overlap."""
    
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    
    for piece in pieces:
        piece_len = len(piece)
        
        if current and current_len + piece_len > chunk_size:
            merged = "".join(current).strip()
            if merged:
                chunks.append(merged)
                
            # Keep trailing pieces that fit within chunk_overlap for context continuity
            overlap_pieces: list[str] = []
            overlap_len = 0
            if chunk_overlap > 0:
                for prev in reversed(current):
                    if overlap_len + len(prev) > chunk_overlap:
                        break
                    overlap_pieces.insert(0, prev)
                    overlap_len += len(prev)
                    
            current = overlap_pieces
            current_len = overlap_len
            
        current.append(piece)
        current_len += piece_len
            
    tail = "".join(current).strip()
    if tail:
        chunks.append(tail)
        
    return chunks
    

def recursive_split_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: tuple[str, ...] = DEFAULT_SEPARATOR,
) -> list[str]:
    """Split text cleanly at natural boundaries with configurable overlap."""
    
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be greater than 0 and less than chunk_size")
    
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    
    pieces = _split_recursive(cleaned, chunk_size, separators)
    return _merge_with_overlap(pieces, chunk_size, chunk_overlap)


def chunk_sections(
    sections: Sequence[ParsedSection],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    base_metadata: MetadataDict | None = None,
) -> list[TextChunk]:
    """Chunk parsed document sections while preserving page/section metadata & global index."""
    
    chunks: list[TextChunk] = []
    global_idx = 0
    doc_offset = 0
    
    for section in sections:
        section_text = normalize_text(section.text)
        if not section_text:
            continue
        
        merged_meta: MetadataDict = {
            **(base_metadata or {}),
            **section.metadata,
        }
        
        split_texts = recursive_split_text(
            section_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        
        search_cursor = 0
        for content in split_texts:
            local_start = section_text.find(content, search_cursor)
            if local_start == -1:
                local_start = search_cursor
            local_end = local_start + len(content)
            # Advance cursor conservatively so overlapping next chunk can still match
            search_cursor = max(search_cursor, local_end - chunk_overlap)
            
            chunks.append(
                TextChunk(
                    content=content,
                    chunk_index=global_idx,
                    start_char=doc_offset + local_start,
                    end_char=doc_offset + local_end,
                    metadata=dict(merged_meta),
                )
            )
            global_idx += 1
            
        doc_offset += len(section_text) + 2 # +2 for "\n\n" between sections
    
    return chunks
        