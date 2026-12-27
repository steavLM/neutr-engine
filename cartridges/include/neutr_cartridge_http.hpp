// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// Zero-dependency POSIX C++20 HTTP/1.1 client & advisory flock guard for NeuTR Cartridges.
// Connects to OpenAI-compatible embedding and inference endpoints with poll() timeouts,
// chunked transfer decoding, and optional HTTPS dispatch via private-header curl.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>

namespace neutr {
namespace http {

// Cross-process advisory POSIX flock RAII guard (prevents lost-update races across writers).
class ScopedFileLock {
 public:
  explicit ScopedFileLock(const std::string& lock_path) {
    fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd_ >= 0) {
      while (::flock(fd_, LOCK_EX) != 0 && errno == EINTR) {}
    }
  }
  ~ScopedFileLock() {
    if (fd_ >= 0) {
      ::flock(fd_, LOCK_UN);
      ::close(fd_);
    }
  }
  ScopedFileLock(const ScopedFileLock&) = delete;
  ScopedFileLock& operator=(const ScopedFileLock&) = delete;
  bool locked() const { return fd_ >= 0; }

 private:
  int fd_ = -1;
};

struct Response {
  int status = 0;
  std::string body;
  std::string error;
  double elapsed_sec = 0.0;
};

struct ParsedUrl {
  std::string host = "127.0.0.1";
  int port = 80;
  std::string path = "/";
  bool valid = false;
};

inline std::string sanitize_header_token(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c != '\r' && c != '\n' && c != '\0') out.push_back(c);
  }
  return out;
}

inline std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

inline std::string trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

inline ParsedUrl parse_url(const std::string& url) {
  ParsedUrl u;
  std::string s = url;
  if (s.rfind("http://", 0) == 0) {
    s = s.substr(7);
  } else if (s.rfind("https://", 0) == 0) {
    s = s.substr(8);
    u.port = 443;
  }
  size_t slash = s.find('/');
  std::string hostport = (slash == std::string::npos) ? s : s.substr(0, slash);
  u.path = (slash == std::string::npos) ? "/" : s.substr(slash);
  size_t colon = hostport.rfind(':');
  if (colon != std::string::npos) {
    u.host = hostport.substr(0, colon);
    u.port = std::atoi(hostport.substr(colon + 1).c_str());
  } else {
    u.host = hostport;
  }
  u.valid = !u.host.empty() && u.port > 0 && u.port <= 65535;
  return u;
}

inline bool write_all(int fd, const char* data, size_t len, int timeout_ms) {
  size_t sent = 0;
  while (sent < len) {
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = POLLOUT;
    int pr = ::poll(&pfd, 1, timeout_ms);
    if (pr <= 0) return false;
#ifdef MSG_NOSIGNAL
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
    ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

inline std::string decode_chunked(const std::string& raw) {
  std::string out;
  size_t pos = 0;
  while (pos < raw.size()) {
    size_t eol = raw.find("\r\n", pos);
    if (eol == std::string::npos) break;
    std::string hex_line = raw.substr(pos, eol - pos);
    size_t semi = hex_line.find(';');
    if (semi != std::string::npos) hex_line = hex_line.substr(0, semi);
    size_t chunk_len = static_cast<size_t>(std::strtoull(hex_line.c_str(), nullptr, 16));
    pos = eol + 2;
    if (chunk_len == 0) break;
    if (chunk_len > raw.size() - pos) {
      out.append(raw, pos, raw.size() - pos);
      break;
    }
    out.append(raw, pos, chunk_len);
    pos += chunk_len;
    if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') pos += 2;
  }
  return out;
}

inline Response request_https_curl(
    const std::string& method,
    const std::string& full_url,
    const std::string& json_body,
    const std::string& bearer_key,
    int timeout_sec,
    const std::map<std::string, std::string>& extra_headers = {}) {
  Response resp;
  auto t0 = std::chrono::steady_clock::now();
  auto finish = [&]() -> Response {
    auto t1 = std::chrono::steady_clock::now();
    resp.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return resp;
  };

  // Write headers to a mode-0600 private temp file so API keys never appear in argv/ps.
  char htmpl[] = "/tmp/neutr_https_hdr_XXXXXX";
  int hfd = ::mkstemp(htmpl);
  if (hfd < 0) {
    resp.error = "Failed creating temp header file for HTTPS";
    return finish();
  }
  std::string hdrs;
  if (method == "POST") hdrs += "Content-Type: application/json\n";
  if (!bearer_key.empty()) hdrs += "Authorization: Bearer " + sanitize_header_token(bearer_key) + "\n";
  for (const auto& [hk, hv] : extra_headers) {
    hdrs += sanitize_header_token(hk) + ": " + sanitize_header_token(hv) + "\n";
  }
  ssize_t wn = ::write(hfd, hdrs.data(), hdrs.size());
  (void)wn;
  ::close(hfd);

  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0) {
    if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
    ::unlink(htmpl);
    resp.error = "pipe() failed for HTTPS";
    return finish();
  }

  pid_t pid = ::fork();
  if (pid == 0) {
    ::dup2(in_pipe[0], STDIN_FILENO);
    ::dup2(out_pipe[1], STDOUT_FILENO);
    int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) { ::dup2(devnull, STDERR_FILENO); ::close(devnull); }
    ::close(in_pipe[0]); ::close(in_pipe[1]);
    ::close(out_pipe[0]); ::close(out_pipe[1]);
    std::string t_str = std::to_string(std::max(5, timeout_sec));
    std::string h_arg = std::string("@") + htmpl;
    if (method == "POST") {
      const char* argv[] = {
          "curl", "-sS", "--proto", "=https", "-g", "--max-time", t_str.c_str(),
          "-w", "\n%{http_code}",
          "-H", h_arg.c_str(),
          "--data-binary", "@-",
          full_url.c_str(),
          nullptr
      };
      ::execvp("curl", const_cast<char* const*>(argv));
    } else {
      const char* argv[] = {
          "curl", "-sS", "--proto", "=https", "-g", "--max-time", t_str.c_str(),
          "-w", "\n%{http_code}",
          "-H", h_arg.c_str(),
          full_url.c_str(),
          nullptr
      };
      ::execvp("curl", const_cast<char* const*>(argv));
    }
    ::_exit(127);
  }
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);

  if (pid < 0) {
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    ::unlink(htmpl);
    resp.error = "fork() failed for HTTPS";
    return finish();
  }

  if (method == "POST") {
    size_t off = 0;
    while (off < json_body.size()) {
      ssize_t n = ::write(in_pipe[1], json_body.data() + off, json_body.size() - off);
      if (n <= 0) {
        if (errno == EINTR) continue;
        break;
      }
      off += static_cast<size_t>(n);
    }
  }
  ::close(in_pipe[1]);

  std::string raw;
  char buf[8192];
  while (true) {
    ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    if (raw.size() + static_cast<size_t>(n) > 64ULL * 1024 * 1024) {
      ::close(out_pipe[0]);
      ::kill(pid, SIGKILL);
      int st = 0;
      ::waitpid(pid, &st, 0);
      ::unlink(htmpl);
      resp.error = "HTTPS response exceeded 64 MiB cap";
      return finish();
    }
    raw.append(buf, static_cast<size_t>(n));
  }
  ::close(out_pipe[0]);

  int wstatus = 0;
  ::waitpid(pid, &wstatus, 0);
  ::unlink(htmpl);

  size_t nl = raw.rfind('\n');
  if (nl == std::string::npos) {
    resp.error = "Malformed HTTPS curl output";
    return finish();
  }
  resp.status = std::atoi(raw.substr(nl + 1).c_str());
  resp.body = raw.substr(0, nl);
  return finish();
}

inline Response request_http(
    const std::string& method,
    const std::string& full_url,
    const std::string& json_body,
    const std::string& bearer_key = "",
    int timeout_sec = 60,
    const std::map<std::string, std::string>& extra_headers = {}) {
  if (full_url.rfind("https://", 0) == 0) {
    return request_https_curl(method, full_url, json_body, bearer_key, timeout_sec, extra_headers);
  }
  Response resp;
  auto t0 = std::chrono::steady_clock::now();
  auto finish = [&]() -> Response {
    auto t1 = std::chrono::steady_clock::now();
    resp.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return resp;
  };

  ParsedUrl u = parse_url(full_url);
  if (!u.valid) {
    resp.error = "Invalid URL: " + full_url;
    return finish();
  }

  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo* res = nullptr;
  std::string port_s = std::to_string(u.port);
  if (::getaddrinfo(u.host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
    resp.error = "DNS/getaddrinfo failed for " + u.host;
    return finish();
  }

  int fd = -1;
  for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
    fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (fd < 0) continue;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);

  if (fd < 0) {
    resp.error = "Connect failed to " + u.host + ":" + port_s;
    return finish();
  }

  std::ostringstream req;
  req << method << " " << u.path << " HTTP/1.1\r\n"
      << "Host: " << u.host << ":" << u.port << "\r\n";
  if (method == "POST") {
    req << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n";
  }
  req << "Connection: close\r\n";
  if (!bearer_key.empty()) {
    req << "Authorization: Bearer " << sanitize_header_token(bearer_key) << "\r\n";
  }
  for (const auto& [hk, hv] : extra_headers) {
    req << sanitize_header_token(hk) << ": " << sanitize_header_token(hv) << "\r\n";
  }
  req << "\r\n";
  std::string head_str = req.str();

  int timeout_ms = std::max(1000, timeout_sec * 1000);
  if (!write_all(fd, head_str.data(), head_str.size(), timeout_ms) ||
      (method == "POST" && !json_body.empty() &&
       !write_all(fd, json_body.data(), json_body.size(), timeout_ms))) {
    ::close(fd);
    resp.error = "Write failed to " + full_url;
    return finish();
  }

  std::string raw;
  raw.reserve(16384);
  char buf[16384];
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
  size_t parsed_hdr_end = std::string::npos;
  bool has_cl = false;
  bool hdr_is_chunked = false;
  size_t expected_cl = 0;
  bool recv_err = false;
  while (true) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      ::close(fd);
      resp.error = "HTTP read timeout (" + std::to_string(timeout_sec) + "s)";
      return finish();
    }
    int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, std::min(rem_ms, 5000));
    if (pr < 0) {
      if (errno == EINTR) continue;
      recv_err = true;
      break;
    }
    if (pr == 0) continue;
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      recv_err = true;
      break;
    }
    if (n == 0) break;
    if (raw.size() + static_cast<size_t>(n) > 64ULL * 1024 * 1024) {
      ::close(fd);
      resp.error = "HTTP response exceeded 64 MiB cap";
      return finish();
    }
    raw.append(buf, static_cast<size_t>(n));
    if (parsed_hdr_end == std::string::npos) {
      parsed_hdr_end = raw.find("\r\n\r\n");
      if (parsed_hdr_end != std::string::npos) {
        std::string hb = raw.substr(0, parsed_hdr_end);
        size_t pos = hb.find("\r\n");
        if (pos != std::string::npos) {
          pos += 2;
          while (pos < hb.size()) {
            size_t eol = hb.find("\r\n", pos);
            std::string ln = (eol == std::string::npos) ? hb.substr(pos) : hb.substr(pos, eol - pos);
            size_t col = ln.find(':');
            if (col != std::string::npos) {
              std::string k = to_lower(trim(ln.substr(0, col)));
              std::string v = to_lower(trim(ln.substr(col + 1)));
              if (k == "content-length") {
                has_cl = true;
                expected_cl = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
              } else if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
                hdr_is_chunked = true;
              }
            }
            if (eol == std::string::npos) break;
            pos = eol + 2;
          }
        }
      }
    }
    if (parsed_hdr_end != std::string::npos && has_cl && !hdr_is_chunked) {
      if (raw.size() - (parsed_hdr_end + 4) >= expected_cl) break;
    }
  }
  ::close(fd);

  size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string::npos) {
    resp.error = recv_err ? "HTTP socket read error" : "Malformed HTTP response (no header terminator)";
    return finish();
  }

  std::string hdr_block = raw.substr(0, hdr_end);
  std::string body_raw = raw.substr(hdr_end + 4);
  if (has_cl && !hdr_is_chunked && body_raw.size() < expected_cl) {
    resp.status = 0;
    resp.error = "Truncated HTTP response body (premature EOF)";
    return finish();
  }
  if (has_cl && !hdr_is_chunked && body_raw.size() > expected_cl) {
    body_raw.resize(expected_cl);
  }

  size_t first_eol = hdr_block.find("\r\n");
  std::string status_line = (first_eol == std::string::npos) ? hdr_block : hdr_block.substr(0, first_eol);
  {
    std::istringstream iss(status_line);
    std::string http_ver;
    iss >> http_ver >> resp.status;
  }

  bool is_chunked = false;
  if (first_eol != std::string::npos) {
    size_t pos = first_eol + 2;
    while (pos < hdr_block.size()) {
      size_t eol = hdr_block.find("\r\n", pos);
      std::string line = (eol == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, eol - pos);
      size_t col = line.find(':');
      if (col != std::string::npos) {
        std::string k = to_lower(trim(line.substr(0, col)));
        std::string v = to_lower(trim(line.substr(col + 1)));
        if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
          is_chunked = true;
        }
      }
      if (eol == std::string::npos) break;
      pos = eol + 2;
    }
  }

  resp.body = is_chunked ? decode_chunked(body_raw) : std::move(body_raw);
  return finish();
}

inline Response post_json(
    const std::string& full_url,
    const std::string& json_body,
    const std::string& bearer_key = "",
    int timeout_sec = 60,
    const std::map<std::string, std::string>& extra_headers = {}) {
  return request_http("POST", full_url, json_body, bearer_key, timeout_sec, extra_headers);
}

inline Response get_url(
    const std::string& full_url,
    const std::string& bearer_key = "",
    int timeout_sec = 15,
    const std::map<std::string, std::string>& extra_headers = {}) {
  return request_http("GET", full_url, "", bearer_key, timeout_sec, extra_headers);
}

}  // namespace http
}  // namespace neutr
