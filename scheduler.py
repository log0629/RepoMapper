import requests
import subprocess
import os
import schedule
import time
import json
import argparse
import functools

# Default values if not provided via CLI or Env
DEFAULT_SERVER_URL = "http://localhost:8000"
DEFAULT_DATA_DIR = "data/repos"
DEFAULT_URL_LIST_FILE = "repos.json"

def update_url_list(server_url, url_list_file):
    """Crawl GitHub ranking and update the URL list file (JSON).""" 
    print(f"Updating URL list... (Server: {server_url}, File: {url_list_file})")
    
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
        crawl_response = requests.post(f"{server_url}/crawl/github-ranking")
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

def process_repositories(server_url, data_dir, url_list_file, max_repos=None, token_limit=1024):
    """Read URL list (JSON) and process (clone/index) repositories."""
    print(f"Processing repositories... (Data Dir: {data_dir}, File: {url_list_file}, Max: {max_repos}, Token Limit: {token_limit})")
    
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

    # Apply Max Repos Limit
    if max_repos and max_repos > 0:
        print(f"Limiting processing to top {max_repos} repositories.")
        urls = urls[:max_repos]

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
        repo_path = os.path.abspath(os.path.join(data_dir, folder_name))
        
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
                f"{server_url}/index",
                json={
                    "root_path": repo_path,
                    "repo_id": folder_name,
                    "token_limit": token_limit
                }
            )
            index_response.raise_for_status()
            print(f"Indexed {folder_name} successfully.")
        except Exception as e:
            print(f"Failed to index {folder_name}: {e}")

def run_job(server_url, data_dir, url_list_file, max_repos=None, token_limit=1024):
    print("Starting daily job...")
    try:
        update_url_list(server_url, url_list_file)
        process_repositories(server_url, data_dir, url_list_file, max_repos, token_limit)
    except Exception as e:
        print(f"Job failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RepoMapper Daily Scheduler")
    parser.add_argument("--once", action="store_true", help="Run the job once and exit (for K8s CronJob)")
    
    # Config arguments
    parser.add_argument("--server-url", default=os.getenv("SERVER_URL", DEFAULT_SERVER_URL), help="API Server URL")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", DEFAULT_DATA_DIR), help="Directory to store cloned repositories")
    parser.add_argument("--url-list-file", default=os.getenv("URL_LIST_FILE", DEFAULT_URL_LIST_FILE), help="Path to the JSON file containing repository URLs")
    parser.add_argument("--max-repos", type=int, default=None, help="Maximum number of repositories to process (for testing)")
    parser.add_argument("--token-limit", type=int, default=1024, help="Token limit for repository mapping")

    args = parser.parse_args()

    print(f"Scheduler Config:")
    print(f"  Server URL: {args.server_url}")
    print(f"  Data Dir: {args.data_dir}")
    print(f"  URL List File: {args.url_list_file}")
    if args.max_repos:
        print(f"  Max Repos: {args.max_repos}")
    print(f"  Token Limit: {args.token_limit}")

    if args.once:
        print("Running job once...")
        run_job(args.server_url, args.data_dir, args.url_list_file, args.max_repos, args.token_limit)
        print("Job completed.")
    else:
        # Schedule to run every day at 00:00
        # For daemon mode, we might not want max_repos to persist forever, but if provided args, it should apply.
        job_func = functools.partial(run_job, server_url=args.server_url, data_dir=args.data_dir, url_list_file=args.url_list_file, max_repos=args.max_repos, token_limit=args.token_limit)
        schedule.every().day.at("00:00").do(job_func)
        
        print("Scheduler started. Waiting for jobs...")
        
        while True:
            schedule.run_pending()
            time.sleep(60)
