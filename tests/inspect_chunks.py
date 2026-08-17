import sys; sys.path.insert(0, "src")
from store import retrieve

queries = [
    "What are the main functions of the AMF?",
    "What triggers an RRC connection re-establishment?",
]

for q in queries:
    print("===", q)
    try:
        r = retrieve(q, top_k=10, threshold=0.0)
        print(f"got {len(r)} results")
        for row in r[:5]:
            print(f"  {row['similarity']:.3f}  {row['spec_id']} §{row['clause_number']} — {row['section_title']}")
    except Exception:
        import traceback
        traceback.print_exc()
    print()