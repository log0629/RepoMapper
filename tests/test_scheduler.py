import unittest
from unittest.mock import patch, MagicMock, mock_open, call
import os
import sys

class TestSchedulerJSON(unittest.TestCase):
    def setUp(self):
        # Mock schedule module
        self.mock_schedule = MagicMock()
        sys.modules['schedule'] = self.mock_schedule

    @patch('scheduler.requests.post')
    @patch('scheduler.os.path.exists')
    @patch('builtins.open', new_callable=mock_open, read_data='[{"url": "https://github.com/manual/repo", "metadata": {"note": "manual"}}]')
    def test_update_url_list(self, mock_file, mock_exists, mock_post):
        # Mocks
        mock_exists.return_value = True # File exists
        
        mock_crawl_response = MagicMock()
        mock_crawl_response.status_code = 200
        mock_crawl_response.json.return_value = {
            "data": [
                {"project_url": "https://github.com/crawled/repo", "stars": 100},
                {"project_url": "https://github.com/manual/repo"} # Duplicate
            ]
        }
        mock_post.return_value = mock_crawl_response
        
        if 'scheduler' in sys.modules:
            del sys.modules['scheduler']
        import scheduler
        from scheduler import update_url_list
        
        update_url_list()
        
        # Verify file write
        handle = mock_file()
        handle.write.assert_called()
        
        written_content = ""
        for c in handle.write.call_args_list:
            written_content += c.args[0]
            
        print(f"DEBUG: Written Content: {written_content}")

        # Basic JSON structure check
        self.assertIn("https://github.com/manual/repo", written_content)
        self.assertIn("https://github.com/crawled/repo", written_content)
        # Check metadata preservation
        self.assertIn('"note": "manual"', written_content)

    @patch('scheduler.requests.post')
    @patch('scheduler.subprocess.run')
    @patch('scheduler.os.path.exists')
    @patch('builtins.open', new_callable=mock_open, read_data='[{"url": "https://github.com/org1/repo1"}, {"url": "https://github.com/org2/repo2"}]')
    def test_process_repositories(self, mock_file, mock_exists, mock_subprocess, mock_post):
        if 'scheduler' in sys.modules:
            del sys.modules['scheduler']
        import scheduler
        from scheduler import process_repositories
        
        mock_index_response = MagicMock()
        mock_index_response.status_code = 200
        mock_post.return_value = mock_index_response
        
        # os.path.exists side effects:
        # 1. process_repositories checks URL list file exists -> True
        # 2. Loop repo1: check if repo folder exists -> True (Update)
        # 3. Loop repo2: check if repo folder exists -> False (Clone)
        mock_exists.side_effect = [True, True, False]
        
        process_repositories()
        
        DATA_DIR = os.getenv("DATA_DIR", "data/repos")
        
        # Verify Git Pull for Repo 1
        expected_repo1_path = os.path.abspath(os.path.join(DATA_DIR, "org1_repo1"))
        mock_subprocess.assert_any_call(
            ["git", "-C", expected_repo1_path, "pull"],
            check=True
        )
        
        # Verify Git Clone for Repo 2
        expected_repo2_path = os.path.abspath(os.path.join(DATA_DIR, "org2_repo2"))
        mock_subprocess.assert_any_call(
            ["git", "clone", "https://github.com/org2/repo2", expected_repo2_path],
            check=True
        )

if __name__ == '__main__':
    unittest.main()
