from graph import build_graph


def main():
    print("=" * 60)
    print("🚀 Text Critic Agent - Starting Analysis")
    print("=" * 60)
    print()

    graph = build_graph()

    initial_state = {
        "filename": "text.txt",
        "text": "",
        "tone": "",
        "grammar_report": None,
        "final_report": None,
        "report_path": "",
        "messages": [],
    }

    try:
        final_state = graph.invoke(initial_state)

        print()
        print("=" * 60)
        print("📊 ANALYSIS RESULTS")
        print("=" * 60)
        print()

        report = final_state["final_report"]

        print(f"📝 Tone: {report.tone}")
        print(f"📈 Grammar Score: {report.grammar_score}/100")
        print(f"✨ Clarity: {report.clarity}")
        print()

        print(f"⚠️  Issues Found ({len(report.issues)}):")
        for i, issue in enumerate(report.issues, 1):
            print(f"   {i}. {issue}")
        print()

        print(f"💡 Rewrite Suggestions ({len(report.rewrite_suggestions)}):")
        for i, suggestion in enumerate(report.rewrite_suggestions, 1):
            print(f"   {i}. {suggestion.original[:50]}...")
            print(f"      → {suggestion.suggestion[:50]}...")
            print(f"      Reason: {suggestion.reason}")
            print()

        print(f"📄 Summary:\n{report.overall_summary}")
        print()

        print("=" * 60)
        print(f"✅ Report saved to: {final_state['report_path']}")
        print("=" * 60)

    except Exception as e:
        print()
        print("=" * 60)
        print(f"❌ Error occurred: {str(e)}")
        print("=" * 60)
        raise


if __name__ == "__main__":
    main()
