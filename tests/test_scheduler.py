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
    @patch('builtins.open', new_callable=mock_open, read_data='[{"url": "https://github.com/org1/repo1"}, {"url": "https://github.com/org2/repo2"}, {"url": "https://github.com/org3/repo3"}]')
    def test_process_repositories(self, mock_file, mock_exists, mock_subprocess, mock_post):
        if 'scheduler' in sys.modules:
            del sys.modules['scheduler']
        import scheduler
        from scheduler import process_repositories
        
        mock_index_response = MagicMock()
        mock_index_response.status_code = 200
        mock_post.return_value = mock_index_response
        
        # Scenario 1: No limit (process all 3)
        # We need mock_exists to return values for 3 valid iterations.
        # But we will test limits in separate calls or subtests.
        
        # Let's test limit=1
        mock_exists.side_effect = [True, False] # URL File check -> True, Repo1 check -> False (Clone)
        
        process_repositories("http://test", "data", "repos.json", max_repos=1)
        
        # Verify only 1 clone called
        self.assertEqual(mock_subprocess.call_count, 1)
        expected_repo1_path = os.path.abspath(os.path.join("data", "org1_repo1"))
        mock_subprocess.assert_called_with(["git", "clone", "https://github.com/org1/repo1", expected_repo1_path], check=True)
        
        # Verify API Index Payload
        mock_post.assert_any_call(
            "http://test/index",
            json={
                "root_path": expected_repo1_path,
                "repo_id": "org1_repo1",
                "token_limit": 1024
            }
        )
        
        # Reset mocks for next sub-test
        mock_subprocess.reset_mock()
        mock_post.reset_mock()
        
        # Scenario 2: Limit=2
        # mocked file has 3 items.
        # side_effect needs: File check(True), Repo1(T), Repo2(T)
        mock_exists.side_effect = [True, True, True] 
        
        # Test custom token limit
        process_repositories("http://test", "data", "repos.json", max_repos=2, token_limit=2048)
        
        # Verify 2 updates
        self.assertEqual(mock_subprocess.call_count, 2)
        # Pull call 1
        path1 = os.path.abspath(os.path.join("data", "org1_repo1"))
        mock_subprocess.assert_any_call(["git", "-C", path1, "pull"], check=True)
         # Pull call 2
        path2 = os.path.abspath(os.path.join("data", "org2_repo2"))
        mock_subprocess.assert_any_call(["git", "-C", path2, "pull"], check=True) 
        
        # Verify NO call for repo3
        path3 = os.path.abspath(os.path.join("data", "org3_repo3"))
        
        # Verify Token Limit passed to API
        mock_post.assert_any_call(
            "http://test/index",
            json={
                "root_path": path1,
                "repo_id": "org1_repo1",
                "token_limit": 2048
            }
        )

        


if __name__ == '__main__':
    unittest.main()
