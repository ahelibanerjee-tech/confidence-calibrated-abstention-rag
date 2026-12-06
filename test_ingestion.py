from ingestion import load_all_pdfs


def main():

    pages = load_all_pdfs()

    print("\n================================")
    print("TOTAL EXTRACTED PAGES:", len(pages))
    print("================================")

    for page in pages:

        print("\n--------------------------------")
        print("Source:", page["source"])
        print("Page:", page["page"])
        print("Text Preview:")
        print(page["text"][:500])


if __name__ == "__main__":
    main()
