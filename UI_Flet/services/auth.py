class AuthState:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._username = ""
        self._nickname = ""
        self._avatar_path = ""
        self._register_time = ""
        self._is_admin = False
        self._is_logged_in = False

    @property
    def username(self):
        return self._username

    @property
    def nickname(self):
        return self._nickname

    @property
    def avatar_path(self):
        return self._avatar_path

    @property
    def register_time(self):
        return self._register_time

    @property
    def is_admin(self):
        return self._is_admin

    @property
    def is_logged_in(self):
        return self._is_logged_in

    def login(self, username, nickname, avatar_path, register_time, is_admin=False):
        self._username = username
        self._nickname = nickname
        self._avatar_path = avatar_path
        self._register_time = str(register_time) if register_time else ""
        self._is_admin = is_admin
        self._is_logged_in = True

    def logout(self):
        self._username = ""
        self._nickname = ""
        self._avatar_path = ""
        self._register_time = ""
        self._is_admin = False
        self._is_logged_in = False
