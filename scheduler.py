import requests
import subprocess
import os
import schedule
import time

SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")
DATA_DIR = os.getenv("DATA_DIR", "data/repos")

import json

def update_url_list():
    """Crawl GitHub ranking and update the URL list file (JSON)."""
    print("Updating URL list...")
    url_list_file = os.getenv("URL_LIST_FILE", "repos.json")
    
    # 1. Read existing repos
    existing_repos = {} # url -> dict
    if os.path.exists(url_list_file):
        try:
            with open(url_list_file, "r") as f:
                data = json.load(f)
                # Ensure data is a list
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and "url" in item:
                            existing_repos[item["url"]] = item
        except Exception as e:
            print(f"Failed to read {url_list_file}: {e}")

    # 2. Crawl new URLs
    try:
        print("Crawling GitHub ranking...")
        crawl_response = requests.post(f"{SERVER_URL}/crawl/github-ranking")
        crawl_response.raise_for_status()
        repos = crawl_response.json().get("data", [])
        print(f"Found {len(repos)} repositories from crawler.")
        
        for repo in repos:
            project_url = repo.get("project_url")
            if project_url:
                if project_url not in existing_repos:
                    # Add new repo
                    existing_repos[project_url] = {"url": project_url}
                # If exists, we keep it as is (preserving metadata)
                
    except Exception as e:
        print(f"Crawling failed: {e}")
        
    # 3. Save updated list
    try:
        with open(url_list_file, "w") as f:
            # Convert back to list
            repo_list = list(existing_repos.values())
            # Sort by URL for stability
            repo_list.sort(key=lambda x: x["url"])
            json.dump(repo_list, f, indent=2)
        print(f"Updated {url_list_file} with {len(existing_repos)} repositories.")
    except Exception as e:
        print(f"Failed to write to {url_list_file}: {e}")

def process_repositories():
    """Read URL list (JSON) and process (clone/index) repositories."""
    print("Processing repositories...")
    url_list_file = os.getenv("URL_LIST_FILE", "repos.json")
    
    if not os.path.exists(url_list_file):
        print(f"URL list file {url_list_file} not found. Skipping processing.")
        return

    urls = []
    try:
        with open(url_list_file, "r") as f:
            data = json.load(f)
            if isinstance(data, list):
                urls = [item.get("url") for item in data if isinstance(item, dict) and item.get("url")]
    except Exception as e:
        print(f"Failed to read {url_list_file}: {e}")
        return

    print(f"Found {len(urls)} repositories to process.")

    for project_url in urls:
        # Extract org and repo name
        # https://github.com/org/repo -> org, repo
        parts = project_url.strip("/").split("/")
        if len(parts) < 2:
            continue
        
        org_name = parts[-2]
        repo_name = parts[-1]
        folder_name = f"{org_name}_{repo_name}"
        repo_path = os.path.abspath(os.path.join(DATA_DIR, folder_name))
        
        # 2. Clone
        if not os.path.exists(repo_path):
            print(f"Cloning {project_url} to {repo_path}...")
            try:
                subprocess.run(["git", "clone", project_url, repo_path], check=True)
            except subprocess.CalledProcessError as e:
                print(f"Failed to clone {project_url}: {e}")
                continue
        else:
            print(f"Repository {folder_name} already exists. Updating...")
            try:
                subprocess.run(["git", "-C", repo_path, "pull"], check=True)
                print(f"Updated {folder_name} successfully.")
            except subprocess.CalledProcessError as e:
                print(f"Failed to update {folder_name}: {e}")
                pass
        
        # 3. Index
        print(f"Indexing {folder_name}...")
        try:
            index_response = requests.post(
                f"{SERVER_URL}/index",
                json={
                    "root_path": repo_path
                }
            )
            index_response.raise_for_status()
            print(f"Indexed {folder_name} successfully.")
        except Exception as e:
            print(f"Failed to index {folder_name}: {e}")

def run_job():
    print("Starting daily job...")
    try:
        update_url_list()
        process_repositories()
    except Exception as e:
        print(f"Job failed: {e}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RepoMapper Daily Scheduler")
    parser.add_argument("--once", action="store_true", help="Run the job once and exit (for K8s CronJob)")
    args = parser.parse_args()

    if args.once:
        print("Running job once...")
        run_job()
        print("Job completed.")
    else:
        # Schedule to run every day at 00:00
        schedule.every().day.at("00:00").do(run_job)
        
        print("Scheduler started. Waiting for jobs...")
        
        while True:
            schedule.run_pending()
            time.sleep(60)
