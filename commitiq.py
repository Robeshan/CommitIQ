import os
import sys
import pickle
import json
import subprocess
import shutil
import argparse
import warnings

# Suppress warnings for cleaner CLI output
warnings.filterwarnings("ignore")

# Third-party libraries
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    from rich.console import Console
    from rich.table import Table
    from rich.progress import track
    from rich.panel import Panel
    from rich.text import Text
except ImportError as e:
    print(f"CRITICAL ERROR: Missing library. {e}")
    print("Run: pip install --user rich nltk scikit-learn pandas")
    sys.exit(1)

# Initialize Rich Dashboard
console = Console()

# 1. Load Models (Vectorizer, Classifier, Lexicon)

def load_models():
    """
    Loads the trained artifacts from the 'model' subdirectory.
    """
    try:
        # Auto-download VADER lexicon if missing
        try:
            nltk.data.find('sentiment/vader_lexicon.zip')
        except LookupError:
            nltk.download('vader_lexicon', quiet=True)

        # DEFINED MODEL PATH
        model_dir = "model"

        # Load Vectorizer
        with open(os.path.join(model_dir, 'tfidf_vectorizer.pkl'), 'rb') as f:
            vectorizer = pickle.load(f)
            
        # Load Classifier
        with open(os.path.join(model_dir, 'bug_classifier_final.pkl'), 'rb') as f:
            classifier = pickle.load(f)
            
        # Load Lexicon
        with open(os.path.join(model_dir, 'tone_lexicon.json'), 'r') as f:
            lexicon = json.load(f)
            
        return vectorizer, classifier, lexicon
        
    except FileNotFoundError as e:
        console.print(f"[bold red]SYSTEM ERROR:[/bold red] Missing model file: {e.filename}")
        console.print(f"[yellow]Action:[/yellow] Ensure the folder '{model_dir}' exists and contains .pkl/.json files.")
        sys.exit(1)


# 2. GIT INTEGRATION

def fetch_commits(repo_url, limit=50):
    """
    Clones a repo temporarily and extracts the latest commit messages.
    """
    temp_dir = "temp_repo_analysis"
    
    # 1. Clean up previous runs
    if os.path.exists(temp_dir):
        try:
            shutil.rmtree(temp_dir)
        except PermissionError:
            console.print("[yellow]Warning: Could not clear temp folder. Trying to proceed...[/yellow]")
    
    console.print(f"[cyan]>> Connecting to GitHub: {repo_url}[/cyan]")
    console.print(f"[dim]   Fetching last {limit} commits...[/dim]")
    
    try:
        # 2. Shallow clone
        subprocess.check_call(
            ["git", "clone", "--depth", str(limit), repo_url, temp_dir],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        
        # 3. Extract logs
        result = subprocess.check_output(
            ["git", "log", "-n", str(limit), "--pretty=format:%h|%an|%s"],
            cwd=temp_dir,
            encoding='utf-8'
        )
        
        # 4. Parse Results
        commits = []
        for line in result.strip().split('\n'):
            parts = line.split('|', 2)
            if len(parts) == 3:
                commits.append({'hash': parts[0], 'author': parts[1], 'msg': parts[2]})
                
        # 5. Cleanup
        try:
            shutil.rmtree(temp_dir)
        except:
            pass 
            
        return commits
        
    except Exception as e:
        console.print(f"[bold red]GIT ERROR:[/bold red] {e}")
        console.print("Make sure Git is installed and the URL is correct.")
        sys.exit(1)

# 3. ANALYSIS LOGIC

def analyze_commit(commit, vectorizer, classifier, lexicon, sia):
    msg = commit['msg']
    
    # --- PHASE A: BUG DETECTION ---
    vec_text = vectorizer.transform([msg])
    is_bug = classifier.predict(vec_text)[0]
    
    if is_bug == 0:
        return None 
        
    # --- PHASE B: TONE ANALYSIS ---
    scores = sia.polarity_scores(msg)
    
    tone = "Neutral"
    urgency_val = scores['neg'] * 10
    text_lower = msg.lower()
    
    # Rule 1: Urgency
    if any(w in text_lower for w in ['deadlock', 'critical', 'fatal', 'panic', 'urgent', 'security']):
        tone = "Urgency"
        urgency_val += 5.0
    # Rule 2: Frustration
    elif scores['neg'] > 0.05:
        tone = "Frustration"
        urgency_val += 2.0
    # Rule 3: Satisfaction
    elif scores['pos'] > 0.05:
        tone = "Satisfaction"
        
    urgency_val = min(urgency_val, 10.0)
    
    # --- PHASE C: PRIORITIZATION ---
    priority = "P3 - Normal"
    if urgency_val >= 8.0:
        priority = "P1 - Critical"
    elif urgency_val >= 5.0:
        priority = "P2 - High"
    
    return {
        'hash': commit['hash'],
        'author': commit['author'],
        'msg': msg,
        'tone': tone,
        'priority': priority,
        'score': round(urgency_val, 1)
    }

# 4. MAIN EXECUTION
if __name__ == "__main__":
    sia = SentimentIntensityAnalyzer()
    
    parser = argparse.ArgumentParser(description="CommitIQ: AI-Powered Bug Triage")
    parser.add_argument("--repo", type=str, required=True, help="GitHub Repository URL")
    parser.add_argument("--limit", type=int, default=50, help="Number of commits to analyze")
    args = parser.parse_args()
    
    # 1. Load Models
    vec, clf, lex = load_models()
    sia.lexicon.update(lex)
    
    # 2. Fetch Data
    raw_commits = fetch_commits(args.repo, args.limit)
    
    # 3. Run Analysis
    analyzed_bugs = []
    for commit in track(raw_commits, description="[green]Processing Intelligence...[/green]"):
        result = analyze_commit(commit, vec, clf, lex, sia)
        if result:
            analyzed_bugs.append(result)
            
    # 4. Sort & Display
    analyzed_bugs.sort(key=lambda x: x['score'], reverse=True)
    
    console.print("\n")
    console.print(Panel.fit("[bold white]CommitIQ: AUTOMATED TRIAGE REPORT[/bold white]", style="bold blue"))
    
    if not analyzed_bugs:
        console.print("[yellow]No bugs detected in the scanned commits.[/yellow]")
    else:
        table = Table(show_header=True, header_style="bold magenta", border_style="blue")
        table.add_column("Priority", width=14)
        table.add_column("Score", justify="center")
        table.add_column("Tone", width=12)
        table.add_column("Commit Message")
        table.add_column("Author", style="dim")
        
        for bug in analyzed_bugs:
            p_style = "green"
            if "P1" in bug['priority']: p_style = "bold red"
            elif "P2" in bug['priority']: p_style = "bold orange1"
            
            t_color = "white"
            if bug['tone'] == "Urgency": t_color = "red"
            elif bug['tone'] == "Frustration": t_color = "orange1"
            elif bug['tone'] == "Satisfaction": t_color = "green"
            
            table.add_row(
                f"[{p_style}]{bug['priority']}[/{p_style}]",
                str(bug['score']),
                f"[{t_color}]{bug['tone']}[/{t_color}]",
                bug['msg'],
                bug['author']
            )
            
        console.print(table)
        console.print(f"\n[dim]Analysis complete. Found {len(analyzed_bugs)} bugs in last {args.limit} commits.[/dim]")