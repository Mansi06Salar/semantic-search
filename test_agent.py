
import basic_agent
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout
from io import StringIO

from basic_agent import (
    parse_action_response,
    choose_action,
    main,
    is_quota_error
)


# A fake API error for testing retry behavior
class FakeAPIError(Exception):
    pass


class TestParseActionResponse(unittest.TestCase):

    def test_valid_action(self):
        response = '{"action": "finish"}'

        actual = parse_action_response(response)

        self.assertEqual(actual, "finish")

    def test_missing_action(self):
        response = '{"task": "get_product_price"}'

        actual = parse_action_response(response)

        self.assertEqual(actual, "ask_user")

    def test_unsupported_action(self):
        response = '{"action": "book_flight"}'

        actual = parse_action_response(response)

        self.assertEqual(actual, "ask_user")

    def test_null_action(self):
        response = '{"action": null}'

        actual = parse_action_response(response)

        self.assertEqual(actual, "ask_user")

    def test_invalid_json(self):
        response = "Hello there!"

        actual = parse_action_response(response)

        self.assertEqual(actual, "ask_user")

    def test_empty_response(self):
        response = ""

        actual = parse_action_response(response)

        self.assertEqual(actual, "ask_user")


class TestChooseAction(unittest.TestCase):

    @patch("basic_agent.client.models.generate_content")
    def test_choose_action_returns_gemini_action(
        self,
        mock_generate_content
    ):

        mock_generate_content.return_value.text = (
            '{"action": "get_delivery_time"}'
        )

        actual = choose_action(
            goal="When will my product arrive?",
            results=[],
            clarifications=[]
        )

        self.assertEqual(actual, "get_delivery_time")
        mock_generate_content.assert_called_once()

    @patch("basic_agent.errors.APIError", new=FakeAPIError)
    @patch("basic_agent.time.sleep")
    @patch("basic_agent.client.models.generate_content")
    def test_retries_after_api_error(
        self,
        mock_generate_content,
        mock_sleep
    ):

        # First call fails, second call succeeds
        mock_generate_content.side_effect = [
            FakeAPIError("Temporary API error"),
            Mock(text='{"action": "get_delivery_time"}')
        ]

        actual = choose_action(
            goal="When will my product arrive?",
            results=[],
            clarifications=[]
        )

        # The successful retry should return the action
        self.assertEqual(actual, "get_delivery_time")

        # Exactly 2 API attempts should have occurred
        self.assertEqual(
            mock_generate_content.call_count,
            2
        )

        # There should be one wait between the two attempts
        mock_sleep.assert_called_once_with(2)


class TestQuotaErrorHandling(unittest.TestCase):

    def test_detects_quota_error_from_message(self):
        error = FakeAPIError(
            "RESOURCE_EXHAUSTED: quota exceeded"
        )

        actual = is_quota_error(error)

        self.assertTrue(actual)

    def test_detects_quota_error_from_code(self):
        error = FakeAPIError("Request failed")
        error.code = 429

        actual = is_quota_error(error)

        self.assertTrue(actual)

    @patch("basic_agent.errors.APIError", new=FakeAPIError)
    @patch("basic_agent.time.sleep")
    @patch("basic_agent.print_quota_message")
    @patch("basic_agent.client.models.generate_content")
    def test_choose_action_does_not_retry_quota_error(
        self,
        mock_generate_content,
        mock_quota_message,
        mock_sleep
    ):

        mock_generate_content.side_effect = FakeAPIError(
            "RESOURCE_EXHAUSTED: quota exceeded"
        )

        actual = choose_action(
            goal="When will my product arrive?",
            results=[],
            clarifications=[]
        )

        # Quota failure should return the API error action
        self.assertEqual(actual, "api_error")

        # Quota errors should not be retried
        mock_generate_content.assert_called_once()

        # The user-friendly quota message should be displayed
        mock_quota_message.assert_called_once()

        # No retry wait should occur
        mock_sleep.assert_not_called()


class TestAgentMain(unittest.TestCase):

    def test_main_executes_selected_tool(self):

        user_goal = "What is the product price?"
        expected_result = "The product costs ₹999."

        with patch(
            "builtins.input",
            return_value=user_goal
        ):

            with patch(
                "basic_agent.choose_action",
                side_effect=[
                    "get_product_price",
                    "finish"
                ]
            ) as mock_choose_action:

                with patch(
                    "basic_agent.get_product_price",
                    return_value=expected_result
                ) as mock_price_tool:

                    with patch.dict(
                        basic_agent.tool_registry,
                        {
                            "get_product_price": mock_price_tool
                        }
                    ):

                        with patch(
                            "basic_agent.generate_final_answer",
                            return_value=expected_result
                        ) as mock_final_answer:

                            main()

        # Tool should execute exactly once
        mock_price_tool.assert_called_once()

        # Agent should make two decisions
        self.assertEqual(
            mock_choose_action.call_count,
            2
        )

        # Final answer should receive the original goal,
        # tool result, and clarification history
        mock_final_answer.assert_called_once_with(
            user_goal,
            expected_result,
            []
        )

    def test_main_prevents_duplicate_tool_execution(self):

        user_goal = "What is the product price?"
        expected_result = "The product costs ₹999."

        with patch(
            "builtins.input",
            return_value=user_goal
        ):

            with patch(
                "basic_agent.choose_action",
                side_effect=[
                    "get_product_price",
                    "get_product_price"
                ]
            ) as mock_choose_action:

                with patch(
                    "basic_agent.get_product_price",
                    return_value=expected_result
                ) as mock_price_tool:

                    with patch.dict(
                        basic_agent.tool_registry,
                        {
                            "get_product_price": mock_price_tool
                        }
                    ):

                        with patch(
                            "basic_agent.generate_final_answer",
                            return_value=expected_result
                        ) as mock_final_answer:

                            main()

        # Tool should not execute twice
        mock_price_tool.assert_called_once()

        # Agent should make two decisions
        self.assertEqual(
            mock_choose_action.call_count,
            2
        )

        # Agent should reuse the result it already collected
        mock_final_answer.assert_called_once_with(
            user_goal,
            expected_result,
            []
        )

    def test_main_stops_after_max_clarification_attempts(self):

        user_inputs = [
            "Help me with something",
            "I need more information",
            "I am not sure",
            "Please help me"
        ]

        captured_output = StringIO()

        with patch(
            "builtins.input",
            side_effect=user_inputs
        ) as mock_input:

            with patch(
                "basic_agent.choose_action",
                return_value="ask_user"
            ) as mock_choose_action:

                with redirect_stdout(captured_output):
                    main()

        # Initial goal + 3 clarification responses
        self.assertEqual(
            mock_input.call_count,
            4
        )

        # Agent makes 4 decisions before stopping
        self.assertEqual(
            mock_choose_action.call_count,
            4
        )

        output = captured_output.getvalue()

        self.assertIn(
            "Maximum clarification attempts reached.",
            output
        )

        self.assertIn(
            "Agent could not recognize the request.",
            output
        )


if __name__ == "__main__":
    unittest.main()
