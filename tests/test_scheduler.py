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
        
        # Pass args
        update_url_list("http://test-server", "repos.json")
        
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
        self.assertIn('"note": "manual"', written_content)
        
        # Verify crawler called with correct URL
        mock_post.assert_called_with("http://test-server/crawl/github-ranking")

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
        
        mock_exists.side_effect = [True, True, False]
        
        # Pass args
        test_data_dir = "test/data/repos"
        process_repositories("http://test-server", test_data_dir, "repos.json")
        
        # Verify Git Pull for Repo 1
        expected_repo1_path = os.path.abspath(os.path.join(test_data_dir, "org1_repo1"))
        mock_subprocess.assert_any_call(
            ["git", "-C", expected_repo1_path, "pull"],
            check=True
        )
        
        # Verify Git Clone for Repo 2
        expected_repo2_path = os.path.abspath(os.path.join(test_data_dir, "org2_repo2"))
        mock_subprocess.assert_any_call(
            ["git", "clone", "https://github.com/org2/repo2", expected_repo2_path],
            check=True
        )
        
        # Verify Index call uses correct server URL and path
        mock_post.assert_any_call(
            "http://test-server/index",
            json={"root_path": expected_repo1_path}
        )

if __name__ == '__main__':
    unittest.main()
