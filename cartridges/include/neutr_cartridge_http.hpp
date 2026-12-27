// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// Zero-dependency POSIX C++20 HTTP/1.1 client, streaming relay, bounded-thread-pool
// server, and advisory flock guard for NeuTR Cartridges.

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
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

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
  std::string content_type;
  std::string body;
  std::string error;
  double elapsed_sec = 0.0;
};

struct Request {
  std::string method;
  std::string path;
  std::map<std::string, std::string> headers;
  std::string body;
};

struct ServerResponse {
  int status = 200;
  std::string content_type = "application/json; charset=utf-8";
  std::string body;
  std::vector<std::pair<std::string, std::string>> extra_headers;
  bool handled_streaming = false;  // True when handler already wrote raw HTTP response to client_fd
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

inline std::string json_escape_min(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c >= 0x20u) out.push_back(static_cast<char>(c));
  }
  return out;
}

inline bool constant_time_eq(const std::string& a, const std::string& b) {
  if (a.size() != b.size() || a.empty()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return diff == 0;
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

  auto parse_port = [](const std::string& ps) -> int {
    if (ps.empty() || ps.size() > 5) return -1;
    for (unsigned char c : ps) {
      if (!std::isdigit(c)) return -1;
    }
    int p = std::atoi(ps.c_str());
    return (p > 0 && p <= 65535) ? p : -1;
  };

  if (!hostport.empty() && hostport.front() == '[') {
    size_t rbr = hostport.find(']');
    if (rbr == std::string::npos) return u;
    u.host = hostport.substr(1, rbr - 1);
    if (rbr + 1 < hostport.size()) {
      if (hostport[rbr + 1] != ':') return u;
      u.port = parse_port(hostport.substr(rbr + 2));
    }
  } else {
    size_t colon = hostport.rfind(':');
    if (colon != std::string::npos) {
      if (hostport.find(':') != colon) return u;
      u.host = hostport.substr(0, colon);
      u.port = parse_port(hostport.substr(colon + 1));
    } else {
      u.host = hostport;
    }
  }
  u.valid = !u.host.empty() && u.port > 0 && u.port <= 65535;
  return u;
}

inline std::string format_host_header(const ParsedUrl& u) {
  std::string h = (u.host.find(':') != std::string::npos) ? ("[" + u.host + "]") : u.host;
  return h + ":" + std::to_string(u.port);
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

inline int connect_tcp(const std::string& host, int port) {
  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo* res = nullptr;
  std::string port_s = std::to_string(port);
  if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
    return -1;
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
  return fd;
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
    std::string t_str = std::to_string(std::max(3, timeout_sec));
    std::string h_arg = std::string("@") + htmpl;
    if (method == "POST") {
      const char* argv[] = {
          "curl", "-sS", "--proto", "=https", "-g", "-L", "--max-time", t_str.c_str(),
          "-w", "\n%{http_code}",
          "-H", h_arg.c_str(),
          "--data-binary", "@-",
          full_url.c_str(),
          nullptr
      };
      ::execvp("curl", const_cast<char* const*>(argv));
    } else {
      const char* argv[] = {
          "curl", "-sS", "--proto", "=https", "-g", "-L", "--max-time", t_str.c_str(),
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

  int fd = connect_tcp(u.host, u.port);
  if (fd < 0) {
    resp.error = "Connect failed to " + u.host + ":" + std::to_string(u.port);
    return finish();
  }

  std::ostringstream req;
  req << method << " " << u.path << " HTTP/1.1\r\n"
      << "Host: " << format_host_header(u) << "\r\n";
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
              std::string v = trim(ln.substr(col + 1));
              std::string vl = to_lower(v);
              if (k == "content-length") {
                has_cl = true;
                expected_cl = static_cast<size_t>(std::strtoull(vl.c_str(), nullptr, 10));
              } else if (k == "transfer-encoding" && vl.find("chunked") != std::string::npos) {
                hdr_is_chunked = true;
              } else if (k == "content-type") {
                resp.content_type = v;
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

  resp.body = hdr_is_chunked ? decode_chunked(body_raw) : std::move(body_raw);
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

// Zero-buffer HTTP/1.1 streaming relay for SSE ("stream": true) upstream responses.
// Injects extra_headers into the upstream response header block before relaying body bytes live.
inline bool relay_http_post_streaming(
    int client_fd,
    const std::string& full_url,
    const std::string& json_body,
    const std::string& bearer_key,
    const std::vector<std::pair<std::string, std::string>>& inject_resp_headers,
    int timeout_sec = 600) {
  if (full_url.rfind("https://", 0) == 0) return false;
  ParsedUrl u = parse_url(full_url);
  if (!u.valid) return false;
  int ufd = connect_tcp(u.host, u.port);
  if (ufd < 0) return false;

  std::ostringstream req;
  req << "POST " << u.path << " HTTP/1.1\r\n"
      << "Host: " << format_host_header(u) << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json_body.size() << "\r\n"
      << "Connection: close\r\n";
  if (!bearer_key.empty()) {
    req << "Authorization: Bearer " << sanitize_header_token(bearer_key) << "\r\n";
  }
  req << "\r\n";
  std::string head_str = req.str();

  int timeout_ms = std::max(1000, timeout_sec * 1000);
  if (!write_all(ufd, head_str.data(), head_str.size(), timeout_ms) ||
      (!json_body.empty() && !write_all(ufd, json_body.data(), json_body.size(), timeout_ms))) {
    ::close(ufd);
    return false;
  }

  // Read upstream response headers first so we can splice X-Neutr-* headers cleanly.
  std::string head_buf;
  char buf[8192];
  size_t hdr_end = std::string::npos;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
  while (hdr_end == std::string::npos && head_buf.size() < 65536) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) { ::close(ufd); return false; }
    int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    struct pollfd pfd {ufd, POLLIN, 0};
    int pr = ::poll(&pfd, 1, std::min(rem_ms, 5000));
    if (pr < 0) { if (errno == EINTR) continue; ::close(ufd); return false; }
    if (pr == 0) continue;
    ssize_t n = ::recv(ufd, buf, sizeof(buf), 0);
    if (n <= 0) { ::close(ufd); return false; }
    head_buf.append(buf, static_cast<size_t>(n));
    hdr_end = head_buf.find("\r\n\r\n");
  }
  if (hdr_end == std::string::npos) { ::close(ufd); return false; }

  std::ostringstream out_hdr;
  out_hdr << head_buf.substr(0, hdr_end) << "\r\n";
  for (const auto& [hk, hv] : inject_resp_headers) {
    out_hdr << sanitize_header_token(hk) << ": " << sanitize_header_token(hv) << "\r\n";
  }
  out_hdr << "\r\n";
  std::string final_hdr = out_hdr.str();
  if (!write_all(client_fd, final_hdr.data(), final_hdr.size(), 15000)) {
    ::close(ufd);
    return true;  // Client already received partial or disconnected
  }

  // Flush any body bytes already read alongside headers, then relay live until upstream EOF.
  if (head_buf.size() > hdr_end + 4) {
    if (!write_all(client_fd, head_buf.data() + hdr_end + 4, head_buf.size() - (hdr_end + 4), 15000)) {
      ::close(ufd);
      return true;
    }
  }
  while (true) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) break;
    int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    struct pollfd pfd {ufd, POLLIN, 0};
    int pr = ::poll(&pfd, 1, std::min(rem_ms, 5000));
    if (pr < 0) { if (errno == EINTR) continue; break; }
    if (pr == 0) continue;
    ssize_t n = ::recv(ufd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    if (!write_all(client_fd, buf, static_cast<size_t>(n), 15000)) break;
  }
  ::close(ufd);
  return true;
}

// ============================================================================
// Bounded-Thread-Pool HTTP/1.1 Server (prevents unbounded detached-thread DoS)
// ============================================================================
class Server {
 public:
  using StreamHandler = std::function<ServerResponse(const Request&, int client_fd)>;

  Server(std::string host, int port, StreamHandler handler, size_t max_workers = 16, size_t max_queue = 64)
      : host_(std::move(host)),
        port_(port),
        handler_(std::move(handler)),
        max_workers_(std::max<size_t>(1, max_workers)),
        max_queue_(std::max<size_t>(1, max_queue)) {}

  // Bind and listen first (returns actual bound port, supporting ephemeral port 0 in tests).
  bool bind_and_listen() {
    ::signal(SIGPIPE, SIG_IGN);
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) return false;

    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (host_ == "0.0.0.0" || host_.empty()) {
      addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) <= 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
      return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
      return false;
    }
    if (::listen(listen_fd_, 128) < 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
      return false;
    }

    struct sockaddr_in bound {};
    socklen_t blen = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&bound), &blen) == 0) {
      bound_port_ = ntohs(bound.sin_port);
    } else {
      bound_port_ = port_;
    }
    return true;
  }

  int bound_port() const { return bound_port_; }

  bool serve_loop() {
    if (listen_fd_ < 0 && !bind_and_listen()) return false;
    running_.store(true);
    std::vector<std::thread> workers;
    workers.reserve(max_workers_);
    for (size_t i = 0; i < max_workers_; ++i) {
      workers.emplace_back([this]() { worker_loop(); });
    }

    while (running_.load()) {
      struct pollfd pfd {};
      pfd.fd = listen_fd_;
      pfd.events = POLLIN;
      int pr = ::poll(&pfd, 1, 200);
      if (pr <= 0) continue;
      int cfd = ::accept(listen_fd_, nullptr, nullptr);
      if (cfd < 0) continue;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (fd_queue_.size() >= max_queue_) {
          const char* busy =
              "HTTP/1.1 503 Service Unavailable\r\n"
              "Content-Type: application/json\r\n"
              "Content-Length: 29\r\n"
              "Connection: close\r\n\r\n"
              "{\"error\":\"server_overloaded\"}";
          write_all(cfd, busy, std::strlen(busy), 1000);
          ::close(cfd);
          continue;
        }
        fd_queue_.push_back(cfd);
      }
      q_cv_.notify_one();
    }

    q_cv_.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      while (!fd_queue_.empty()) {
        ::close(fd_queue_.front());
        fd_queue_.pop_front();
      }
    }
    ::close(listen_fd_);
    listen_fd_ = -1;
    return true;
  }

  void stop() {
    running_.store(false);
    q_cv_.notify_all();
  }

 private:
  std::string host_;
  int port_ = 0;
  int bound_port_ = 0;
  StreamHandler handler_;
  size_t max_workers_ = 16;
  size_t max_queue_ = 64;
  int listen_fd_ = -1;
  std::atomic<bool> running_{false};
  std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::deque<int> fd_queue_;

  void worker_loop() {
    while (true) {
      int cfd = -1;
      {
        std::unique_lock<std::mutex> lk(q_mu_);
        q_cv_.wait(lk, [&]() { return !running_.load() || !fd_queue_.empty(); });
        if (!running_.load() && fd_queue_.empty()) return;
        if (fd_queue_.empty()) continue;
        cfd = fd_queue_.front();
        fd_queue_.pop_front();
      }
      handle_client(cfd);
    }
  }

  static const char* status_phrase(int code) {
    switch (code) {
      case 200: return "OK";
      case 400: return "Bad Request";
      case 401: return "Unauthorized";
      case 403: return "Forbidden";
      case 404: return "Not Found";
      case 409: return "Conflict";
      case 415: return "Unsupported Media Type";
      case 500: return "Internal Server Error";
      case 502: return "Bad Gateway";
      case 503: return "Service Unavailable";
      default:  return "OK";
    }
  }

  void handle_client(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    std::string raw;
    char buf[8192];
    size_t hdr_end = std::string::npos;
    size_t content_length = 0;

    while (hdr_end == std::string::npos && raw.size() < 65536) {
      struct pollfd pfd {fd, POLLIN, 0};
      if (::poll(&pfd, 1, 15000) <= 0) { ::close(fd); return; }
      ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) { ::close(fd); return; }
      raw.append(buf, static_cast<size_t>(n));
      hdr_end = raw.find("\r\n\r\n");
    }
    if (hdr_end == std::string::npos) { ::close(fd); return; }

    Request req;
    std::string hdrs = raw.substr(0, hdr_end);
    size_t first_eol = hdrs.find("\r\n");
    std::string req_line = (first_eol == std::string::npos) ? hdrs : hdrs.substr(0, first_eol);
    {
      std::istringstream iss(req_line);
      iss >> req.method >> req.path;
      size_t qpos = req.path.find('?');
      if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);
    }
    if (first_eol != std::string::npos) {
      size_t pos = first_eol + 2;
      while (pos < hdrs.size()) {
        size_t eol = hdrs.find("\r\n", pos);
        std::string line = (eol == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, eol - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
          std::string k = to_lower(trim(line.substr(0, col)));
          std::string v = trim(line.substr(col + 1));
          req.headers[k] = v;
          if (k == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
          }
        }
        if (eol == std::string::npos) break;
        pos = eol + 2;
      }
    }

    if (content_length > 16ULL * 1024 * 1024) {
      const char* big =
          "HTTP/1.1 400 Bad Request\r\n"
          "Content-Type: application/json\r\n"
          "Content-Length: 26\r\n"
          "Connection: close\r\n\r\n"
          "{\"error\":\"body_too_large\"}";
      write_all(fd, big, std::strlen(big), 5000);
      ::close(fd);
      return;
    }

    req.body = raw.substr(hdr_end + 4);
    while (req.body.size() < content_length) {
      struct pollfd pfd {fd, POLLIN, 0};
      if (::poll(&pfd, 1, 30000) <= 0) { ::close(fd); return; }
      ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      req.body.append(buf, static_cast<size_t>(n));
    }
    if (content_length > 0 && req.body.size() < content_length) {
      const char* tr =
          "HTTP/1.1 400 Bad Request\r\n"
          "Content-Type: application/json\r\n"
          "Content-Length: 26\r\n"
          "Connection: close\r\n\r\n"
          "{\"error\":\"truncated_body\"}";
      write_all(fd, tr, std::strlen(tr), 5000);
      ::close(fd);
      return;
    }
    if (content_length > 0 && req.body.size() > content_length) {
      req.body.resize(content_length);
    }

    ServerResponse out;
    try {
      out = handler_(req, fd);
    } catch (const std::exception& e) {
      out.status = 400;
      out.body = "{\"error\":\"" + json_escape_min(e.what()) + "\"}";
      out.handled_streaming = false;
    }

    if (!out.handled_streaming) {
      std::ostringstream oss;
      oss << "HTTP/1.1 " << out.status << " " << status_phrase(out.status) << "\r\n"
          << "Content-Type: " << sanitize_header_token(out.content_type) << "\r\n"
          << "Cache-Control: no-store\r\n"
          << "X-Content-Type-Options: nosniff\r\n";
      for (const auto& [hk, hv] : out.extra_headers) {
        oss << sanitize_header_token(hk) << ": " << sanitize_header_token(hv) << "\r\n";
      }
      oss << "Content-Length: " << out.body.size() << "\r\n"
          << "Connection: close\r\n\r\n";
      std::string h = oss.str();
      write_all(fd, h.data(), h.size(), 15000);
      if (!out.body.empty()) write_all(fd, out.body.data(), out.body.size(), 15000);
    }
    ::close(fd);
  }
};

}  // namespace http
}  // namespace neutr
