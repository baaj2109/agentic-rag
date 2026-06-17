import pytest
import asyncio
from agentic_rag.agent.tools.calculator import calculator

@pytest.mark.asyncio
async def test_calculator_security_list_multiplication():
    # This should fail or be blocked
    result = await calculator("[1]*1000000")
    assert "Error" in result or "Disallowed" in result

@pytest.mark.asyncio
async def test_calculator_security_attribute_access():
    # Attempting to access attributes should fail
    result = await calculator("''.__class__")
    assert "Error" in result or "Disallowed" in result

@pytest.mark.asyncio
async def test_calculator_security_large_exponentiation():
    # Very large exponentiation should be handled or blocked
    result = await calculator("2**1000000000")
    assert "Error" in result or "too large" in result
