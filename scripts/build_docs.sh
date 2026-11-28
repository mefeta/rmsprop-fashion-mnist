#!/usr/bin/env bash
# Build report/report.pdf (and presentation/slides.pdf when it exists) with the installed TeX distribution.
# BasicTeX has no latexmk, so this script runs: pdflatex -> bibtex -> pdflatex -> pdflatex.
# It fails if LaTeX reports an error or any undefined citation or reference.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_ROOT"
[ -d /Library/TeX/texbin ] && export PATH="/Library/TeX/texbin:$PATH"
command -v pdflatex >/dev/null || { echo "pdflatex not found: install a TeX distribution (e.g. BasicTeX)"; exit 1; }

build() {  # $1 = folder, $2 = file name without .tex, $3 = yes|no (run bibtex)
  local dir="$1" name="$2"
  if [ ! -f "$dir/$name.tex" ]; then echo "skipping $dir/$name.tex (not written yet)"; return 0; fi
  ( cd "$dir"
    pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" > "$name.build.log"
    if [ "$3" = yes ]; then bibtex "$name" >> "$name.build.log"; fi
    pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" >> "$name.build.log"
    pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" >> "$name.build.log" )
  if grep -E "Citation .* undefined|Reference .* undefined|There were undefined|Undefined result" "$dir/$name.log"; then
    echo "ERROR: undefined citations, references or result keys in $dir/$name.tex"
    exit 1
  fi
  echo "built $dir/$name.pdf ($(pdfinfo "$dir/$name.pdf" | grep Pages | tr -s ' '))"
}

TARGET="${1:-all}"   # all | report | slides
if [ "$TARGET" = all ] || [ "$TARGET" = report ]; then build report report yes; fi
if { [ "$TARGET" = all ] || [ "$TARGET" = slides ]; } && [ -f presentation/slides.tex ]; then build presentation slides no; fi
