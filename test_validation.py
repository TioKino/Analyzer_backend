"""
Tests para el módulo de validación
"""

import pytest
from validation import (
    validate_limit,
    sanitize_string,
    validate_track_id,
    ValidationError,
    RateLimiter,
    MAX_SEARCH_LIMIT,
)


# ============================================================================
# TESTS DE VALIDACIÓN DE RANGOS
# ============================================================================

class TestValidateLimit:
    """Tests para validate_limit"""
    
    def test_valid_limit(self):
        """Test límite válido"""
        assert validate_limit(50) == 50
    
    def test_zero_returns_one(self):
        """Test que 0 retorna 1"""
        assert validate_limit(0) == 1
    
    def test_negative_returns_one(self):
        """Test que negativo retorna 1"""
        assert validate_limit(-10) == 1
    
    def test_exceeds_max_returns_max(self):
        """Test que exceder máximo retorna máximo"""
        assert validate_limit(5000) == MAX_SEARCH_LIMIT
    
    def test_custom_max(self):
        """Test límite máximo personalizado"""
        assert validate_limit(100, max_limit=50) == 50


# ============================================================================
# TESTS DE SANITIZACIÓN DE STRINGS
# ============================================================================

class TestSanitizeString:
    """Tests para sanitize_string"""
    
    def test_normal_string(self):
        """Test string normal"""
        assert sanitize_string("Hello World") == "Hello World"
    
    def test_removes_extra_spaces(self):
        """Test que elimina espacios extra"""
        assert sanitize_string("  Hello   World  ") == "Hello World"
    
    def test_truncates_long_string(self):
        """Test que trunca strings largos"""
        long_str = "a" * 1000
        result = sanitize_string(long_str, max_length=100)
        assert len(result) == 100
    
    def test_removes_dangerous_chars(self):
        """Test que elimina caracteres peligrosos"""
        result = sanitize_string("Hello<script>alert()</script>")
        assert "<" not in result
        assert ">" not in result
    
    def test_detects_sql_injection(self):
        """Test que detecta SQL injection"""
        with pytest.raises(ValidationError):
            sanitize_string("'; DROP TABLE users; --")
    
    def test_none_returns_empty(self):
        """Test que None retorna vacío si permitido"""
        assert sanitize_string(None, allow_empty=True) == ""
    
    def test_none_raises_if_required(self):
        """Test que None lanza error si requerido"""
        with pytest.raises(ValidationError):
            sanitize_string(None, allow_empty=False)


class TestValidateTrackId:
    """Tests para validate_track_id"""
    
    def test_valid_md5(self):
        """Test MD5 válido"""
        valid_md5 = "d41d8cd98f00b204e9800998ecf8427e"
        assert validate_track_id(valid_md5) == valid_md5
    
    def test_normalizes_case(self):
        """Test que normaliza a minúsculas"""
        upper_md5 = "D41D8CD98F00B204E9800998ECF8427E"
        assert validate_track_id(upper_md5) == upper_md5.lower()
    
    def test_empty_raises(self):
        """Test que vacío lanza error"""
        with pytest.raises(ValidationError):
            validate_track_id("")
    
    def test_invalid_format_raises(self):
        """Test que formato inválido lanza error"""
        with pytest.raises(ValidationError):
            validate_track_id("not-a-valid-id!")


# ============================================================================
# TESTS DE RATE LIMITER
# ============================================================================

class TestRateLimiter:
    """Tests para RateLimiter"""
    
    def test_allows_first_request(self):
        """Test que permite primera solicitud"""
        limiter = RateLimiter(max_requests=10)
        assert limiter.is_allowed("client1") is True
    
    def test_allows_multiple_within_limit(self):
        """Test que permite múltiples dentro del límite"""
        limiter = RateLimiter(max_requests=10)
        for _ in range(5):
            assert limiter.is_allowed("client2") is True
    
    def test_blocks_when_exceeded(self):
        """Test que bloquea cuando se excede"""
        limiter = RateLimiter(max_requests=3)
        for _ in range(3):
            limiter.is_allowed("client3")
        assert limiter.is_allowed("client3") is False
    
    def test_different_clients_independent(self):
        """Test que clientes diferentes son independientes"""
        limiter = RateLimiter(max_requests=2)
        limiter.is_allowed("clientA")
        limiter.is_allowed("clientA")
        # clientA está al límite
        assert limiter.is_allowed("clientA") is False
        # clientB es independiente
        assert limiter.is_allowed("clientB") is True
    
    def test_get_remaining(self):
        """Test obtener requests restantes"""
        limiter = RateLimiter(max_requests=10)
        limiter.is_allowed("client4")
        limiter.is_allowed("client4")
        assert limiter.get_remaining("client4") == 8


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
