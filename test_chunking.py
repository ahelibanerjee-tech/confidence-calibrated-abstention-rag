from ingestion import load_all_pdfs
from chunking import chunk_text


def main():

    pages = load_all_pdfs()

    chunks = chunk_text(pages)

    print("\n===================================")
    print("TOTAL PAGES:", len(pages))
    print("TOTAL CHUNKS:", len(chunks))
    print("===================================")

    for chunk in chunks[:5]:

        print("\n-----------------------------------")
        print("Chunk ID:", chunk["chunk_id"])
        print("Source:", chunk["source"])
        print("Page:", chunk["page"])
        print("Text:", chunk["text"][:300])


if __name__ == "__main__":
    main()
