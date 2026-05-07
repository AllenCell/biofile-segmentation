# verify-app

Verify the Streamlit application works correctly by actually using it. Detect state management bugs, cache issues, and UI problems that static tests miss.

**Usage:**
- `/verify-app` - Smart test based on git changes
- `/verify-app full` - Full comprehensive test
- `/verify-app quick` - Just startup and navigation

---

## Step 1: Analyze What Changed

```
`git diff --name-only HEAD`
```

```
`git diff HEAD`
```

Based on the changed files, determine test scope:

| Files Changed | Test Focus |
|---------------|------------|
| `bfs2/ui/streamlit_app/pages/*` | Test specific pages that changed |
| `bfs2/ui/streamlit_app/state.py` | **Critical**: Test session state, persistence, navigation |
| `bfs2/preprocessing/*` | Test Preprocess page, parameter changes, execution |
| `bfs2/segmentation/*` | Test Segment page, visualization, results |
| `bfs2/tracking/*` | Test Tracking page, parameter updates |
| `bfs2/features/*` | Test Features page |
| `bfs2/config/*` | **Critical**: Test CSV load/save, parameter persistence |
| `tests/*` only | Skip app testing, just confirm /verify passed |

---

## Step 2: Start Streamlit

```bash
# Kill any existing streamlit processes
pkill -f "streamlit run" || true

# Start app in background on port 8501
streamlit run BFS.py --server.port=8501 &
STREAMLIT_PID=$!
echo "Started Streamlit with PID: $STREAMLIT_PID"

# Wait for startup
sleep 10

# Check if process is still running
if ! ps -p $STREAMLIT_PID > /dev/null; then
    echo "ERROR: Streamlit failed to start"
    exit 1
fi
```

---

## Step 3: Use Claude Chrome Extension to Test

**Important**: You must actually USE the Chrome extension to navigate to http://localhost:8501 and interact with the app. Don't just describe what you would do - actually do it.

### Quick Test (Always Run)
1. Navigate to http://localhost:8501
2. Verify home page loads without errors
3. Check navigation: Click through sidebar pages
4. Look for any visible error messages or stack traces
5. Report: "App starts and basic navigation works" or list issues

### Targeted Test (Based on Changes)

**If state management changed (`state.py`):**
- Change parameters → switch pages → return → verify parameters persisted
- Upload a file → navigate away → return → verify file still loaded
- Execute a process → check state updates correctly
- Look for: "Session state lost", "Cache not invalidating", "Stale data"

**If preprocessing changed (`bfs2/preprocessing/`):**
- Go to Preprocess page
- Load test data (or upload small test file)
- Change denoise/black reference parameters
- Verify UI updates correctly
- Click "Run Preprocessing" if test data available
- Check for errors in execution
- Look for: "Parameters don't update UI", "Cache shows stale preview"

**If segmentation changed (`bfs2/segmentation/`):**
- Go to Segment page
- Load preprocessed data or test data
- Change segmentation parameters (model, diameter, flow_threshold)
- Verify parameters update correctly
- Run segmentation if quick test data available
- Check visualization loads
- Look for: "Cellpose settings not applied", "Mask display broken"

**If tracking changed (`bfs2/tracking/`):**
- Go to Tracking page
- Change tracking parameters
- Verify overlap threshold, gap closing parameters update
- Look for: "Parameters not saved", "Tracking mode not switching"

**If config/CSV changed (`bfs2/config/`):**
- Test parameter CSV load/save
- Change parameters → Save CSV → Reload → Verify persisted
- Try loading default CSV
- Look for: "CSV not loading", "Parameters not saving", "Type conversion errors"

**If UI pages changed (`bfs2/ui/streamlit_app/pages/`):**
- Go to the specific page that changed
- Test all widgets on that page
- Verify form submissions work
- Check for layout issues
- Look for: "Widget callback broken", "Form doesn't submit", "Layout shifted"

### Full Test (Only if requested with "full" arg)
- Test all pages systematically
- Test complete workflows: Input → Preprocess → Segment → Track → Features
- Test CSV parameter persistence across workflow
- Test error handling (bad inputs, missing files)
- Test visualization components
- Report comprehensive findings

---

## Step 4: Report Findings

Format:
```
## verify-app Results

**Scope**: [quick/targeted/full]
**Changed files**: [list key files]

### Startup
✅ App started successfully on port 8501
✅ No startup errors in console

### Navigation
✅ All pages load without errors
✅ Sidebar navigation works

### Functional Tests
[Based on what you actually tested]

✅ Preprocess page: Parameters update correctly
✅ State persistence: Session state maintained across pages
⚠️  Found issue: Denoise model change doesn't update preview
❌ Cache bug: Uploaded file lost after switching to Segment page

### State/Cache Issues
[Critical bugs to report]
- None found / List issues

### Recommendations
- Fix cache invalidation in preprocess.py:145
- Add session state persistence for uploaded files
```

**If critical bugs found:**
- Describe the bug clearly
- Show exact steps to reproduce
- Note which file likely has the issue
- Don't fix automatically - ask user if they want you to fix

---

## Step 5: Cleanup

```bash
# Kill streamlit process
kill $STREAMLIT_PID 2>/dev/null || pkill -f "streamlit run BFS.py"

# Verify cleanup
sleep 2
if pgrep -f "streamlit run BFS.py" > /dev/null; then
    echo "Warning: Streamlit process still running"
    pkill -9 -f "streamlit run"
fi

echo "Cleanup complete"
```

---

## Notes

- **Focus on behavior, not just rendering**: Does it work correctly, not just "does element exist"
- **Test what changed**: Don't test unrelated functionality unless doing full test
- **Catch subtle bugs**: State management, cache invalidation, incorrect data display
- **Use your understanding**: You know the codebase, test intelligently
- **Actually use the Chrome extension**: Navigate, click, interact - don't just describe

---

## Integration with Workflow

```bash
# Standard workflow
/verify        # Static checks first
/verify-app    # Runtime verification (smart, based on changes)
/commit-push-pr

# After major UI changes
/verify        # Static checks
/verify-app full  # Comprehensive test
/simplify      # If needed
/verify-app    # Re-test after simplification
/commit-push-pr

# Quick sanity check
/verify-app quick  # Just startup and navigation
```
