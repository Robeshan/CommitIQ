"""
=============================================================================
BUG TRIAGE PRO: AUTOMATED RESEARCH CLI
=============================================================================
Author: Research Group IIT 18
Description: Analyzes GitHub repositories for Bug Severity & Developer Tone.
"""

import os
import sys
import pickle
import json
import subprocess
import shutil
import argparse
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from rich.console import Console
from rich.table import Table
from rich.progress import track
from rich.panel import Panel
from rich.text import Text

# Initialize Rich Dashboard
console = Console()

# ---------------------------------------------------------
# 1. ENGINE LOADER (The Brains)
# ---------------------------------------------------------
def load_models():
    """Loads the trained artifacts from the Research Phase."""
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        with open('bug_classifier_final.pkl', 'rb') as f:
            classifier = pickle.load(f)
        with open('tone_lexicon.json', 'r') as f:
            lexicon = json.load(f)
        return vectorizer, classifier, lexicon
    except FileNotFoundError:
        console.print("[bold red]ERROR:[/bold red] Model files not found!")
        console.print("Ensure 'tfidf_vectorizer.pkl', 'bug_classifier_final.pkl', and 'tone_lexicon.json' are in this folder.")
        sys.exit(1)

# ---------------------------------------------------------
# 2. GIT INTEGRATION (The Fetcher)
# ---------------------------------------------------------
def fetch_commits(repo_url, limit=50):
    """Clones a repo temporarily and extracts commit messages."""
    temp_dir = "temp_repo_analysis"
    
    # Clean up previous runs
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        
    console.print(f"[cyan]>> Cloning {repo_url} (Last {limit} commits)...[/cyan]")
    
    try:
        # Shallow clone for speed
        subprocess.check_call(
            ["git", "clone", "--depth", str(limit), repo_url, temp_dir],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        
        # Extract logs: Hash | Author | Message
        result = subprocess.check_output(
            ["git", "log", "-n", str(limit), "--pretty=format:%h|%an|%s"],
            cwd=temp_dir,
            encoding='utf-8'
        )
        
        commits = []
        for line in result.strip().split('\n'):
            parts = line.split('|', 2)
            if len(parts) == 3:
                commits.append({'hash': parts[0], 'author': parts[1], 'msg': parts[2]})
                
        # Cleanup
        shutil.rmtree(temp_dir)
        return commits
        
    except Exception as e:
        console.print(f"[bold red]GIT ERROR:[/bold red] {e}")
        console.print("Make sure Git is installed and the URL is correct.")
        sys.exit(1)

# ---------------------------------------------------------
# 3. ANALYSIS LOGIC (The Research Core)
# ---------------------------------------------------------
def analyze_commit(commit, vectorizer, classifier, lexicon, sia):
    msg = commit['msg']
    
    # --- A. BUG DETECTION (Objective 1) ---
    vec_text = vectorizer.transform([msg])
    is_bug = classifier.predict(vec_text)[0] # 1 or 0
    
    if is_bug == 0:
        return None # Skip non-bugs for the Triage Report
        
    # --- B. TONE ANALYSIS (Objective 2) ---
    scores = sia.polarity_scores(msg)
    
    # Apply Research Heuristics
    tone = "Neutral"
    urgency_val = scores['neg'] * 10
    
    # Check Lexicon & Rules
    text_lower = msg.lower()
    
    # 1. Urgency
    if any(w in text_lower for w in ['deadlock', 'critical', 'fatal', 'panic', 'urgent']):
        tone = "Urgency"
        urgency_val += 5.0
    # 2. Frustration (Hyper-Sensitive)
    elif scores['neg'] > 0.05:
        tone = "Frustration"
        urgency_val += 2.0
    # 3. Satisfaction
    elif scores['pos'] > 0.05:
        tone = "Satisfaction"
        
    # Cap Score
    urgency_val = min(urgency_val, 10.0)
    
    # --- C. PRIORITY RANKING (Objective 3) ---
    priority = "P3 - Normal"
    if urgency_val >= 8.0: priority = "P1 - Critical"
    elif urgency_val >= 5.0: priority = "P2 - High"
    
    return {
        'hash': commit['hash'],
        'author': commit['author'],
        'msg': msg,
        'tone': tone,
        'priority': priority,
        'score': round(urgency_val, 1)
    }

# ---------------------------------------------------------
# 4. MAIN EXECUTION
# ---------------------------------------------------------
if __name__ == "__main__":
    # Setup NLTK
    nltk.download('vader_lexicon', quiet=True)
    sia = SentimentIntensityAnalyzer()
    
    # Parse Args
    parser = argparse.ArgumentParser(description="AI Bug Triage Tool")
    parser.add_argument("--repo", type=str, required=True, help="GitHub URL to analyze")
    parser.add_argument("--limit", type=int, default=50, help="Number of commits to scan")
    args = parser.parse_args()
    
    # 1. Load Brains
    vec, clf, lex = load_models()
    # Inject Custom Lexicon
    sia.lexicon.update(lex)
    
    # 2. Fetch Data
    raw_commits = fetch_commits(args.repo, args.limit)
    
    # 3. Analyze
    analyzed_bugs = []
    for commit in track(raw_commits, description="[green]Analyzing Commits...[/green]"):
        result = analyze_commit(commit, vec, clf, lex, sia)
        if result:
            analyzed_bugs.append(result)
            
    # 4. Sort (Highest Urgency First)
    analyzed_bugs.sort(key=lambda x: x['score'], reverse=True)
    
    # 5. Render Dashboard
    console.print("\n")
    console.print(Panel.fit("[bold white]BUG TRIAGE & PRIORITIZATION REPORT[/bold white]", style="bold blue"))
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Priority", width=12)
    table.add_column("Score", justify="right")
    table.add_column("Tone", width=12)
    table.add_column("Commit Message")
    table.add_column("Author", style="dim")
    
    for bug in analyzed_bugs:
        # Color Coding Rows
        p_style = "green"
        if "P1" in bug['priority']: p_style = "bold red"
        elif "P2" in bug['priority']: p_style = "bold orange1"
        
        table.add_row(
            f"[{p_style}]{bug['priority']}[/{p_style}]",
            str(bug['score']),
            bug['tone'],
            bug['msg'],
            bug['author']
        )
        
    console.print(table)
    console.print(f"\n[dim]Analysis complete. Found {len(analyzed_bugs)} bugs in last {args.limit} commits.[/dim]")