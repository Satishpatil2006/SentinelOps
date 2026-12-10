
import logging
from functools import wraps


# ==========================================
# SENTINELOPS ACCESS CONTROL SYSTEM
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("SentinelOps.AccessControl")


# ==========================================
# ROLE DEFINITIONS
# ==========================================

ROLES = {
    "SUPER_ADMIN": {
        "view_dashboard",
        "view_metrics",
        "view_alerts",
        "manage_alerts",
        "manage_users",
        "manage_security",
        "view_audit_logs",
        "manage_system",
        "export_reports"
    },

    "SECURITY_ADMIN": {
        "view_dashboard",
        "view_metrics",
        "view_alerts",
        "manage_alerts",
        "manage_users",
        "manage_security",
        "view_audit_logs",
        "export_reports"
    },

    "SECURITY_ANALYST": {
        "view_dashboard",
        "view_metrics",
        "view_alerts",
        "manage_alerts",
        "export_reports"
    },

    "IT_OPERATOR": {
        "view_dashboard",
        "view_metrics",
        "view_alerts",
        "manage_system"
    },

    "AUDITOR": {
        "view_dashboard",
        "view_metrics",
        "view_alerts",
        "view_audit_logs",
        "export_reports"
    }
}


# ==========================================
# ROLE VALIDATION
# ==========================================

def validate_role(role):

    if not role:
        return False

    return role.upper() in ROLES


# ==========================================
# CHECK USER PERMISSIONS
# ==========================================

def has_permission(user, permission):

    if not isinstance(user, dict):
        return False

    if user.get("is_active") is not True:
        return False

    role = user.get("role")

    if not validate_role(role):
        return False

    permissions = ROLES[role.upper()]

    return permission in permissions


# ==========================================
# ACCESS VERIFICATION
# ==========================================

def check_access(user, permission):

    if has_permission(user, permission):

        logger.info(
            "ACCESS GRANTED | User: %s | Permission: %s",
            user.get("username"),
            permission
        )

        return True

    logger.warning(
        "ACCESS DENIED | User: %s | Permission: %s",
        user.get("username", "UNKNOWN")
        if isinstance(user, dict) else "UNKNOWN",
        permission
    )

    return False


# ==========================================
# REQUIRE PERMISSION DECORATOR
# ==========================================

def require_permission(permission):

    def decorator(function):

        @wraps(function)
        def wrapper(user, *args, **kwargs):

            if not check_access(user, permission):
                raise PermissionError(
                    f"Access denied. Required permission: {permission}"
                )

            return function(user, *args, **kwargs)

        return wrapper

    return decorator


# ==========================================
# GET ROLE PERMISSIONS
# ==========================================

def get_role_permissions(role):

    if not validate_role(role):
        return []

    return sorted(ROLES[role.upper()])


# ==========================================
# GET ALL AVAILABLE ROLES
# ==========================================

def get_available_roles():

    return list(ROLES.keys())


# ==========================================
# CHECK ACTIVE USER
# ==========================================

def validate_user_session(user):

    if not isinstance(user, dict):
        return False

    required_fields = [
        "username",
        "role",
        "is_active"
    ]

    for field in required_fields:

        if field not in user:
            return False

    return (
        bool(user["username"])
        and validate_role(user["role"])
        and user["is_active"] is True
    )


# ==========================================
# EXAMPLE PROTECTED FUNCTIONS
# ==========================================

@require_permission("manage_users")
def manage_users(user):

    return "User management access granted."


@require_permission("view_alerts")
def view_security_alerts(user):

    return "Security alerts access granted."


@require_permission("manage_security")
def manage_security_settings(user):

    return "Security settings access granted."


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("     SENTINELOPS ACCESS CONTROL SYSTEM")
    print("=" * 55)

    test_users = [
        {
            "username": "admin",
            "role": "SUPER_ADMIN",
            "is_active": True
        },
        {
            "username": "analyst",
            "role": "SECURITY_ANALYST",
            "is_active": True
        },
        {
            "username": "auditor",
            "role": "AUDITOR",
            "is_active": True
        }
    ]

    for user in test_users:

        print("\nUSER:", user["username"])
        print("ROLE:", user["role"])

        print(
            "View alerts:",
            check_access(user, "view_alerts")
        )

        print(
            "Manage users:",
            check_access(user, "manage_users")
        )

        print(
            "Manage security:",
            check_access(user, "manage_security")
        )

    print("\nAvailable roles:")

    for role in get_available_roles():
        print(role)

    print("\nAccess control testing completed.")
