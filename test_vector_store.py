from indexing import build_index
from vector_store import VectorStore


def main():

    total = build_index()

    count = VectorStore().get_collection_count()

    print("\n==============================")
    print("EXPECTED CHUNKS:", total)
    print("STORED CHUNKS:", count)
    print("MATCH:", total == count)
    print("==============================")


if __name__ == "__main__":
    main()
