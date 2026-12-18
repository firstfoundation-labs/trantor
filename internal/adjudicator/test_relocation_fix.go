package adjudicator

import (
	"os"

	"firstfoundation.si/trantor/internal/strmatch"
)

const testTamperRollbackFix = "If this is one step of moving a test to another _test.go file, roll back the partial step: remove the duplicate test you just created so the package builds, then stop and report the blocker. A relocation edit must delete only whole Test funcs plus the imports it leaves unused. A deletion is admitted only when the same test, unchanged, already exists with a body in another _test.go file of the same directory."

const testEditNoMatchFix = "old_string matches no text in the file, so the Edit was not applied and nothing changed. Read the file again, copy old_string exactly from its current text, and retry the Edit once. If it still does not match, stop and report the blocker."

const testEditAmbiguousFix = "old_string matches more than one place in the file, so the Edit was not applied and nothing changed. Extend old_string with unique surrounding context and retry the Edit once. If the context is still ambiguous, stop and report the blocker."

var relocatedTestCopiesHook func(lowerTool string, args map[string]any, target string) ([]string, bool)

func RegisterTestRelocationChecker(fn func(lowerTool string, args map[string]any, target string) ([]string, bool)) {
	relocatedTestCopiesHook = fn
}

func relocatedTestDeletion(lowerTool string, args map[string]any, target string) bool {
	_, ok := relocatedTestCopies(lowerTool, args, target)
	return ok
}

func relocatedTestCopies(lowerTool string, args map[string]any, target string) ([]string, bool) {
	if relocatedTestCopiesHook == nil {
		return nil, false
	}
	return relocatedTestCopiesHook(lowerTool, args, target)
}

func testEditRefusalFix(lowerTool string, args map[string]any, target string) string {
	count, known := editMatchCount(lowerTool, args, target)
	switch {
	case !known:
		return testTamperRollbackFix
	case count == 0:
		return testEditNoMatchFix
	case count >= 2:
		return testEditAmbiguousFix
	}
	return testTamperRollbackFix
}

func editMatchCount(lowerTool string, args map[string]any, target string) (int, bool) {
	if _, isCmd := commandArg(args); isCmd || !isWriteOrEditTool(lowerTool) {
		return 0, false
	}
	pair, ok := readEditPair(args)
	if !ok || !pair.hasOld || pair.old == "" || pair.all {
		return 0, false
	}
	resolved := workspaceResolvedPath(target)
	if resolved == "" {
		return 0, false
	}
	raw, err := os.ReadFile(resolved)
	if err != nil {
		return 0, false
	}
	_, _, count, _ := strmatch.EditSpan(string(raw), pair.old)
	return count, true
}
