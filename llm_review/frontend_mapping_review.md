Review the document at {file_path}, which maps the "Frontend Experience" section of the architecture to the existing codebase.

## Document content

{file_content}

{context_files}

## Review instructions

Compare this mapping document against both the architecture doc (docs/amplify_architecture.qmd, especially the "Frontend Experience" section and Appendix E) and the actual code in apps/sim_ai/.

In your review, address:

1. **Accuracy**: Are the code references correct? Do the file paths, class names, and line numbers actually exist and match what's described? Flag any stale or incorrect references.

2. **Completeness**: Are there frontend-relevant code paths that the document misses? Check core/agent/, core/workflows/, api/, and the React frontend for anything not mentioned.

3. **Mapping gaps**: For each architecture concept (Decision Points, Interaction Modes, Approval Thresholds, Labeled Geometry, Artifact Visibility, Escape Hatches), does the document clearly state what exists today vs what's missing?

4. **Actionability**: Does the document make it clear what needs to be built? Are the "gaps" specific enough to turn into implementation tasks?

5. **Contradictions**: Does anything in this mapping contradict the architecture doc or the code?

Be specific. Reference file paths and line numbers where relevant.
